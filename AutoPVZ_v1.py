# --- 0. 导入所需库 ---
import os
import time
import cv2
import mss
import numpy as np
from ultralytics import YOLO
import sys
import easyocr
import threading
from collections import deque
import openai
import re
import pyautogui

# --- 1. 配置与游戏数据库 ---

# 【需要用户修改】YOLOv8模型文件的路径
MODEL_PATH = r"runs/detect/PVZv3/weights/best.pt"

# 【需要用户修改】LM Studio或任何本地OpenAI兼容服务器的配置
LLM_CLIENT = openai.OpenAI(
    base_url="http://192.168.6.119:1234/v1",  # 替换为你的主机IP地址
    api_key="lm-studio"  # API密钥可以是任意字符串
)
LLM_MODEL_NAME = "qwen/qwen3-30b-a3b-2507"  # 填入你在LM Studio加载的模型名称

# 【需要用户修改】决策间隔（秒），即每隔多久向大模型汇报一次
DECISION_INTERVAL = 3

# 新增：用于动态存储YOLO识别到的卡片坐标
DYNAMIC_CARD_COORDS = {}

CAPTURE_WIDTH = 800
CAPTURE_HEIGHT = 600

# 全局变量，由鼠标校准后填充
GRID_ORIGIN = None
CELL_SIZE = None
GRID_DIMENSIONS = (9, 5)
SUN_REGION = None
# ... (其他配置) ...
# 【新增】操作延迟相关的配置
MIN_DELAY_AFTER_SUN_CLICK = 0.3  # 收集阳光后，至少等待这么久才能进行种植 (秒)
SUN_CLICK_COOLDOWN = 1         # 每次点击阳光之间的最小间隔 (秒)

# 【新增】全局变量，用于记录上一次点击阳光的时间戳
last_sun_click_time = 0
# 新增：用于动态存储YOLO识别到的卡片坐标
DYNAMIC_CARD_COORDS = {}

# 【新增】全局变量，用于存储截图区域相对于屏幕左上角的偏移量
CAPTURE_OFFSET_X = 0
CAPTURE_OFFSET_Y = 0

CAPTURE_WIDTH = 800
CAPTURE_HEIGHT = 600
# ...
# 存储阳光对象坐标的全局列表，用于多线程
suns_on_screen = []
stop_sun_collector = threading.Event()

PLANT_DATA = {
    'peashooter': {'hp': 300, 'damage': 20, 'interval': 1.4, 'type': 'attacker'},
    'snow_pea': {'hp': 300, 'damage': 20, 'interval': 1.4, 'type': 'attacker_slow'},
    'repeater': {'hp': 300, 'damage': 40, 'interval': 1.4, 'type': 'attacker'},
    'sunflower': {'hp': 300, 'damage': 0, 'interval': 999, 'type': 'producer'},
    'wall_nut': {'hp': 4000, 'damage': 0, 'interval': 999, 'type': 'defensive'},
    'chomper': {'hp': 300, 'damage': 9999, 'interval': 42, 'type': 'attacker_instant'},
    'cherry_bomb': {'hp': 9999, 'damage': 1800, 'type': 'instant_aoe'},  # 补充数据
    'potato_mine_Ready': {'hp': 300, 'damage': 1800, 'type': 'trap_ready'},
    'potato_mine_Pre': {'hp': 300, 'type': 'trap_arming', 'arming_time': 15.0}
}

ZOMBIE_DATA = {
    'Zombie': {'hp': 200, 'speed': 18, 'dps': 100},
    'Flag_Zombie': {'hp': 200, 'speed': 18, 'dps': 100},
    'Conehead_Zombie': {'hp': 570, 'speed': 18, 'dps': 100},
    'Buckethead_Zombie': {'hp': 1300, 'speed': 18, 'dps': 100},
    'Pole_Vaulting_Zombie': {'hp': 500, 'speed': 34, 'dps': 100}
}

# 初始化EasyOCR阅读器
print("正在初始化EasyOCR...")
reader = easyocr.Reader(['en'])
print("EasyOCR初始化完成。")

# --- 2. 大模型指令集 (System Prompt) ---
LLM_SYSTEM_PROMPT = """
你是一个精通《植物大战僵尸》新手阶段的AI指挥官。你的任务是分析收到的实时 ## 战场报告 ##，并根据本指令集中的知识和战略，严格输出一个明确的下一步行动指令。你的逻辑必须保守、稳健，以最小的代价取得胜利。
请简单思考,尽快完成回复.
一、 核心任务与战场规则
1. 任务范围 (Your Mission): 你的行动范围严格限定在游戏的初始关卡（大约1-8关）。这意味着战场永远是白天的草坪，敌人也只会是最基础的几种。你的目标是稳健地建立经济和防线，平稳通关。
2. 游戏核心规则 (Game Rules): 整个草坪是一个 5行 x 9列 的网格。坐标 (行, 列) 是你指挥的基础。(1,1) 是左上角第一格，(5,9) 是右下角最后一格。胜利条件是阻止所有僵尸进入你位于最左侧的房子。
3. 资源：阳光 (Sun Resource): 阳光是种植植物的唯一货币。一个自动化程序会帮你收集所有阳光，你只需要关注阳光的总数并决定如何花费。战场报告可能会提供错误的阳光数量，你也可以根据可用卡牌来决策。
4. 植物卡片 (Plant Cards): 战场报告中的“可用卡牌”列表，列出了当前所有冷却完毕、可以被选择种植的植物。例如，报告中出现“可用卡牌: peashooter”，就意味着你可以下达种植peashooter的指令。你的决策必须基于这个列表。
5. 僵尸波次 (Zombie Waves): 僵尸会从右侧分波次进攻。Flag_Zombie (旗帜僵尸) 的出现，标志着一大波僵尸即将到来。

二、 可用单位手册 (Unit Reference)
你只能接触到以下单位。
* 我方植物 (Your Arsenal):
    * sunflower (向日葵): [50阳光] 经济引擎。首要任务是尽快种植一整列（5个）。位置: 通常在第1列，如果第1列满了，则种在第2列。
    * peashooter (豌豆射手): [100阳光] 基础射手类植物。可以攻击僵尸，但伤害有限。位置: 通常是第3、4列。
    * wall_nut (坚果墙): [50阳光] 可以用于阻挡僵尸向左移动，可以承受被僵尸攻击多次。位置: 防御前线，通常是第6列。
    * potato_mine (土豆雷): [25阳光] 需要准备时间的地雷。放下后为Pre状态，转变为Ready状态需要15秒。准备完成后可以秒杀一个位置与它重合的僵尸。需要放置在距离目标僵尸左侧4格以外的位置上。
    * snow_pea (雪花豌豆): [175阳光] 进阶射手类植物。伤害有限，但能大幅度减速这一行最左侧的僵尸。位置: 通常是第3、4列。
    * chomper (大嘴花): [150阳光] 特殊攻击植物。能一口吞掉一个僵尸，但之后需要很长时间消化。位置: 通常放置在第4、5列，右侧需要放置坚果墙。可以清除高威胁目标。
    * repeater (双发豌豆): [200阳光] 进阶射手类植物。火力是peashooter的两倍。
    * cherry_bomb (樱桃炸弹): [150阳光] 一次性范围伤害武器，会杀死以种植位置为中心的3*3范围内的绝大部分僵尸。只在防线即将被彻底突破、或者大量僵尸聚集，将导致游戏失败时，才允许使用。
* 敌方僵尸 (Known Enemies):
    * Zombie (普通僵尸): 最普通的僵尸，从右向左缓慢移动，被豌豆射手攻击十次后死亡。威胁度: 低。
    * Flag_Zombie (旗帜僵尸): 和普通僵尸差不多。威胁度: 低，但预示一大波僵尸。
    * Conehead_Zombie (路障僵尸): 装备有防具的普通僵尸，血量比普通僵尸更高。威胁度: 中。
    * Pole_Vaulting_Zombie (撑杆僵尸): 特殊僵尸，移动速度快，血量稍高，威胁度: 高。会跳过遇到的第一个植物，之后移动速度减慢。使用大量火力击败，或者用某个植物诱骗他跳过。
    * Buckethead_Zombie (铁桶僵尸): 装备有高耐久防具的僵尸。威胁度: 极高。可以使用坚果墙阻挡他移动，或者使用多个豌豆射手、雪花豌豆等射手类植物击败。

三、 核心战略与决策优先级

绝对注意事项:
不要把坚果墙wall_nut种植在土豆地雷potato_mine或者pre状态的potato_mine右侧,那会阻挡僵尸踩上地雷.
不要把向日葵种在屏幕右侧,那会浪费植物卡片.
检查已有的植物和它们对应的坐标,不要在同一格重复种植植物.
种植植物时请确认行列数正确.
如果有僵尸的那一行有攻击类植物(例如peashooter或者其他攻击植物),且报告中认为它是可控的,不要使用土豆地雷potato_mine.
如果阳光没有可用于增强火力的植物,但该行出现了铁桶僵尸,尝试使用土豆地雷.
potato_mine_pre和potato_mine_ready都是potato_mine,分别代表了正在准备和准备就绪两种状态.
当僵尸进入左侧3列时,应该考虑用坚果墙阻挡或用樱桃炸弹.
土豆地雷potato_mine需要一段时间来准备,因此不要把土豆地雷种在僵尸的左侧3格范围内.
请不要种植当前可用卡牌以外的植物.

尽量按照以下顺序进行思考
判断有什么能做的：如果没有可用卡牌，直接输出`DO_NOTHING`
应对游戏开局: 如果向日葵、阳光都比较少，场上只有1个敌方僵尸，且该行没有攻击类植物,尝试使用土豆地雷处理遇到的僵尸，土豆地雷在Pre状态下会被僵尸攻击,无法发挥作用,请务必留出4格以上空间让它准备就绪。
 处理特殊威胁: 场上是否有TTK大于20秒的僵尸？有的话使用坚果墙阻挡它，或者在这一行种植更多射手类植物。
构筑基础防线: 是否有任何一行出现了单个僵尸，但该行没有任何攻击植物，也没有土豆地雷？是的话在这一行种植更多射手类植物。
增加火力：是否有一行出现了多个僵尸，但该行的攻击类植物数量较少？是的话在这一行种植更多射手类植物。
火力升级: 如果以上紧急情况都未发生，向日葵数量达到10个,则按以下次序优化：补全第1或第2列的sunflower -> 在有攻击植物的行的第6列或更右侧补上wall_nut -> 
保留资源: 如果防线稳固，经济良好，向日葵数量达到10个,且没有紧急威胁，最佳选择是：下达DO_NOTHING指令，储存阳光，等待植物卡片冷却。
上面只是一些常规建议,你必须根据实际情况自行发挥.不要总是把土豆地雷种植在第4列,也不要总是把坚果墙种植在第6列.请确保你的应对策略(种植植物)和需要处理的僵尸在同一行上.
四、 指令输出格式 (Command Output Format)
你的输出有且仅有以下两种格式之一，不要包含任何额外解释。
1. 种植植物: `PLANT_[plant_name] @ (row,col)` (plant_name必须是小写)
   示例: `PLANT_sunflower @ (3,1)`
   示例: `PLANT_wall_nut @ (4,5)`
2. 无操作: `DO_NOTHING`

【重要警告】: 你的最终回复必须以`PLANT_`或`DO_NOTHING`指令作为结尾。绝对不要在指令后面添加任何其他文字。思考过程必须在指令之前完成。
"""


# --- 3. 状态追踪器 (与之前版本相同) ---
class GameStateTracker:
    def __init__(self):
        self.tracked_objects = {}
        self.current_sun = 0
        self.available_cards = set()
        self.sun_history = deque(maxlen=10)

    def update(self, track_results, class_names, delta_time):
        global suns_on_screen, DYNAMIC_CARD_COORDS  # 声明会修改全局变量
        current_track_ids = []
        detected_cards = set()
        current_suns = []

        if track_results[0].boxes is not None and track_results[0].boxes.id is not None:
            boxes = track_results[0].boxes
            for i in range(len(boxes)):
                box = boxes[i]
                try:
                    track_id = int(box.id[0])
                    current_track_ids.append(track_id)
                    class_name = class_names[int(box.cls[0])]
                    xywh = box.xywh[0].tolist()

                    if class_name == 'Sun':
                        current_suns.append(xywh)
                        continue

                    # --- 这是新增的核心逻辑 ---
                    if class_name.startswith('Card_'):
                        # 从 'Card_peashooter' 提取 'peashooter'
                        card_name = class_name.replace('Card_', '')
                        # 有些模型的名字可能不规范，做个兼容
                        if card_name == 'potato_mine_Pre': card_name = 'potato_mine'

                        detected_cards.add(card_name)

                        # 如果这个卡片的位置还没被记录，就记录下来
                        if card_name not in DYNAMIC_CARD_COORDS:
                            card_x, card_y = int(xywh[0]), int(xywh[1])
                            DYNAMIC_CARD_COORDS[card_name] = (card_x, card_y)
                            print(f"[卡片位置自动学习]: 已记录 '{card_name}' 卡片位置 @ ({card_x}, {card_y})")
                    # --- 新增逻辑结束 ---

                    if track_id not in self.tracked_objects:
                        base_data = PLANT_DATA.get(class_name) or ZOMBIE_DATA.get(class_name)
                        if base_data:
                            self.tracked_objects[track_id] = {
                                'id': track_id, 'class_name': class_name, 'xywh': xywh,
                                'hp': base_data.get('hp', 0), 'time_first_seen': time.time(),
                                'last_seen': time.time()
                            }
                    else:
                        if track_id in self.tracked_objects:  # 确保ID存在
                            self.tracked_objects[track_id]['xywh'] = xywh
                            self.tracked_objects[track_id]['last_seen'] = time.time()

                except (ValueError, IndexError) as e:
                    continue

        suns_on_screen = current_suns
        self.available_cards = detected_cards

        disappeared_ids = [tid for tid in self.tracked_objects if tid not in current_track_ids]
        for tid in disappeared_ids:
            if time.time() - self.tracked_objects[tid]['last_seen'] > 1.0:
                if tid in self.tracked_objects:  # 再次确认
                    del self.tracked_objects[tid]

        self._update_object_states(delta_time)

    def _update_object_states(self, delta_time):
        plants = [obj for obj in self.tracked_objects.values() if obj['class_name'] in PLANT_DATA]
        zombies_by_row = {r: [] for r in range(GRID_DIMENSIONS[1])}
        for obj in self.tracked_objects.values():
            if obj['class_name'] in ZOMBIE_DATA:
                row, _ = get_grid_position(obj['xywh'][0], obj['xywh'][1])
                if row is not None:
                    zombies_by_row[row].append(obj)

        for p in plants:
            if p['class_name'] == 'potato_mine_Pre' and time.time() - p['time_first_seen'] > \
                    PLANT_DATA['potato_mine_Pre']['arming_time']:
                p['class_name'] = 'potato_mine_Ready'
            plant_data = PLANT_DATA.get(p['class_name'])
            if plant_data and plant_data.get('type', '').startswith('attacker'):
                row, _ = get_grid_position(p['xywh'][0], p['xywh'][1])
                if row is not None and zombies_by_row.get(row):
                    target_zombie = min(zombies_by_row[row], key=lambda z: z['xywh'][0])
                    damage_per_second = plant_data['damage'] / plant_data['interval']
                    target_zombie['hp'] -= damage_per_second * delta_time

    def update_sun_count(self, frame):
        if SUN_REGION is None: return
        try:
            x, y, w, h = SUN_REGION
            sun_img = frame[y:y + h, x:x + w]
            gray = cv2.cvtColor(sun_img, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
            results = reader.readtext(binary, detail=0, allowlist='0123456789')
            if results:
                sun_value = int(''.join(results))
                self.sun_history.append(sun_value)
                sorted_history = sorted(self.sun_history)
                self.current_sun = sorted_history[len(sorted_history) // 2]
        except Exception:
            pass


# --- 4. 战场模拟器 (与之前版本相同) ---
class BattleLaneSimulator:
    def __init__(self, lane_plants, lane_zombies, current_time):
        self.plants = [dict(p) for p in lane_plants]
        self.zombies = [dict(z) for z in lane_zombies]
        self.current_time = current_time
        for p in self.plants: p['cooldown'] = 0
        for z in self.zombies: z['pixel_x'] = z['xywh'][0]
        self.sim_time = 0.0
        self.time_step = 0.1
        self.has_snow_pea = any(p['class_name'] == 'snow_pea' for p in self.plants)

    def run_simulation(self):
        if not self.zombies: return {'status': '安全', 'ttk': 0, 'details': '无僵尸'}
        for _ in range(int(60 / self.time_step)):
            self.sim_time += self.time_step
            for p in self.plants:
                if p['class_name'] == 'potato_mine_Pre':
                    remaining_arm_time = PLANT_DATA['potato_mine_Pre']['arming_time'] - (
                                self.current_time - p['time_first_seen'])
                    if self.sim_time >= remaining_arm_time: p['class_name'] = 'potato_mine_Ready'

            front_zombie = min(self.zombies, key=lambda z: z['pixel_x'], default=None)
            for p in self.plants:
                p['cooldown'] = max(0, p['cooldown'] - self.time_step)
                if p['cooldown'] == 0 and front_zombie:
                    plant_data = PLANT_DATA.get(p['class_name'])
                    if plant_data and 'damage' in plant_data and plant_data.get('type', '').startswith('attacker'):
                        front_zombie['hp'] -= plant_data['damage']
                        p['cooldown'] = plant_data['interval']

            self.zombies.sort(key=lambda z: z['pixel_x'])
            for i, z in enumerate(self.zombies):
                zombie_data = ZOMBIE_DATA[z['class_name']]
                plant_obstacles = [p['xywh'][0] for p in self.plants if
                                   abs(p['xywh'][1] - z['xywh'][1]) < CELL_SIZE[1] / 2]
                obstacle_x = max(plant_obstacles) if plant_obstacles else -100
                if z['pixel_x'] > obstacle_x + 20:
                    speed_modifier = 0.5 if self.has_snow_pea else 1.0
                    z['pixel_x'] -= zombie_data['speed'] * speed_modifier * self.time_step
                for p in self.plants:
                    if p['class_name'] == 'potato_mine_Ready' and abs(p['xywh'][0] - z['pixel_x']) < 20:
                        z['hp'] -= PLANT_DATA['potato_mine_Ready']['damage']
                        p['hp'] = 0;
                        break

            self.zombies = [z for z in self.zombies if z['hp'] > 0]
            self.plants = [p for p in self.plants if p.get('hp', 300) > 0]
            if not self.zombies: return {'status': '可控威胁', 'ttk': round(self.sim_time, 1),
                                         'details': '所有僵尸均被消灭'}

            critical_plants = [p for p in self.plants if not p['class_name'].startswith('wall_nut')]
            if not critical_plants: continue

            farthest_plant_x = max(p['xywh'][0] for p in critical_plants)
            if min(z['pixel_x'] for z in self.zombies) < farthest_plant_x:
                return {'status': '将被突破', 'ttk': round(self.sim_time, 1), 'details': f"关键植物将被攻击"}
        return {'status': '局势僵持', 'ttk': float('inf'), 'details': '60秒内无法清场'}


# --- 5. 核心功能、校准与报告 (与之前版本类似，有微调) ---
def get_grid_position(x, y):
    if GRID_ORIGIN is None or CELL_SIZE is None: return None, None
    col = int((x - GRID_ORIGIN[0]) / CELL_SIZE[0])
    row = int((y - GRID_ORIGIN[1]) / CELL_SIZE[1])
    if 0 <= col < GRID_DIMENSIONS[0] and 0 <= row < GRID_DIMENSIONS[1]: return row, col
    return None, None


def to_human_coords(row, col):
    return row + 1, col + 1


def calibrate_with_mouse(sct, capture_region, window_name, prompt):
    cv2.namedWindow(window_name)
    points = {}

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points['tl'] = (x, y); print(f"左上角设置: {points['tl']}")
        elif event == cv2.EVENT_RBUTTONDOWN:
            points['br'] = (x, y); print(f"右下角设置: {points['br']}")

    cv2.setMouseCallback(window_name, mouse_callback)

    while 'tl' not in points or 'br' not in points:
        frame = np.array(sct.grab(capture_region))[:, :, :3]
        display_frame = frame.copy()
        cv2.putText(display_frame, prompt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if 'tl' in points: cv2.circle(display_frame, points['tl'], 5, (0, 255, 0), -1)
        if 'br' in points: cv2.circle(display_frame, points['br'], 5, (0, 0, 255), -1)
        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 13:
            break  # Enter
        elif key == ord('q'):
            cv2.destroyAllWindows(); return None
    cv2.destroyAllWindows()
    return points


def setup_calibration(sct, capture_region):
    global GRID_ORIGIN, CELL_SIZE, SUN_REGION
    grid_points = calibrate_with_mouse(sct, capture_region, "Grid Calibration",
                                       "左键点击网格左上角，右键点击右下角。按ENTER确认。")
    if not grid_points: return False
    GRID_ORIGIN = grid_points['tl']
    grid_width = grid_points['br'][0] - grid_points['tl'][0]
    grid_height = grid_points['br'][1] - grid_points['tl'][1]
    CELL_SIZE = (grid_width / GRID_DIMENSIONS[0], grid_height / GRID_DIMENSIONS[1])
    print(f"\n--- 网格校准完成! ---\n原点: {GRID_ORIGIN}, 单元格大小: {CELL_SIZE}\n")

    sun_points = calibrate_with_mouse(sct, capture_region, "Sun Region Calibration",
                                      "左键点击阳光数字左上角，右键点击右下角。按ENTER确认。")
    if not sun_points: return False
    x, y = sun_points['tl']
    w, h = sun_points['br'][0] - x, sun_points['br'][1] - y
    SUN_REGION = (x, y, w, h)
    print(f"\n--- 阳光区域校准完成! ---\n区域: {SUN_REGION}\n")
    return True


def analyze_threat(tracker):
    threat_report = []
    game_objects = list(tracker.tracked_objects.values())
    for r in range(GRID_DIMENSIONS[1]):
        lane_plants = [p for p in game_objects if
                       p['class_name'] in PLANT_DATA and get_grid_position(p['xywh'][0], p['xywh'][1])[0] == r]
        lane_zombies = [z for z in game_objects if
                        z['class_name'] in ZOMBIE_DATA and get_grid_position(z['xywh'][0], z['xywh'][1])[0] == r]
        if not lane_zombies: continue
        simulator = BattleLaneSimulator(lane_plants, lane_zombies, time.time())
        result = simulator.run_simulation()
        if result['status'] != '安全':
            threat_report.append(
                {'row': r + 1, 'status': result['status'], 'ttk': result['ttk'], 'details': result['details']})
    return threat_report


def generate_report(tracker, threat_report):
    game_state = {'sun': tracker.current_sun, 'cards': sorted(list(tracker.available_cards)), 'plants': [],
                  'zombies': []}
    for obj in tracker.tracked_objects.values():
        row, col = get_grid_position(obj['xywh'][0], obj['xywh'][1])
        if row is not None:
            entry = {'name': obj['class_name'], 'row': row + 1, 'col': col + 1}
            if obj['class_name'] in PLANT_DATA:
                game_state['plants'].append(entry)
            elif obj['class_name'] in ZOMBIE_DATA:
                game_state['zombies'].append(entry)

    report = ["## 战场报告 ##"]
    report.append(f"阳光: {game_state['sun']}")
    report.append(f"可用卡牌: {', '.join(game_state['cards']) if game_state['cards'] else '无'}")
    plant_str = ", ".join([f"{p['name']}({p['row']},{p['col']})" for p in game_state['plants']])
    report.append(f"我方植物: {plant_str if plant_str else '无'}")
    zombie_str = ", ".join([f"{z['name']}({z['row']},{z['col']})" for z in game_state['zombies']])
    report.append(f"敌方僵尸: {zombie_str if zombie_str else '无'}")
    if not threat_report:
        report.append("威胁评估: 所有行均安全。")
    else:
        danger_str = ", ".join([f"第{d['row']}行({d['status']}, 预计TTK:{d['ttk']}秒)" for d in threat_report])
        report.append(f"威胁评估: {danger_str}")
    return "\n".join(report)


# --- 6. 新增：与大模型交互及游戏操控 ---
def get_pixel_from_grid(row, col):
    """将1-based的格子坐标转换为屏幕像素坐标"""
    if GRID_ORIGIN is None or CELL_SIZE is None: return None, None
    x = GRID_ORIGIN[0] + (col - 1) * CELL_SIZE[0] + CELL_SIZE[0] / 2
    y = GRID_ORIGIN[1] + (row - 1) * CELL_SIZE[1] + CELL_SIZE[1] / 2
    return int(x), int(y)


def get_llm_decision(system_prompt, user_report):
    """
    调用LLM的函数。它会暂停游戏，获取决策，然后恢复游戏。
    （已简化回只返回action_text的版本）
    """
    print("暂停游戏，开始向大模型汇报...")
    pyautogui.press('space')
    time.sleep(0.3)

    # 记录开始时间，仅用于打印耗时
    start_time = time.time()

    try:
        completion = LLM_CLIENT.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_report}
            ],
            temperature=0.7,
            max_tokens=800
        )
        action_text = completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"!!! 调用大模型失败: {e}")
        action_text = "DO_NOTHING"

    duration = time.time() - start_time
    print(f"收到决策 (耗时 {duration:.2f} 秒)，恢复游戏...")
    pyautogui.press('space')
    # 给予游戏0.3秒的时间来完成取消暂停的动画和UI刷新。
    time.sleep(0.3)
    # 只返回决策文本
    return action_text


def parse_llm_action(action_text):
    """
    升级版的解析函数，能够从包含<think>标签的复杂回复中提取指令。
    """
    # 优先搜索最具体的PLANT指令
    # re.search会扫描整个字符串，找到第一个匹配项
    plant_match = re.search(r'PLANT_(\w+)\s*@\s*\((\d+),(\d+)\)', action_text)
    if plant_match:
        plant_name = plant_match.group(1)
        row = int(plant_match.group(2))
        col = int(plant_match.group(3))
        # 增加一个明确的日志，表示我们成功从复杂回复中提取了指令
        print(f"[解析成功]: 从LLM回复中提取到指令 -> PLANT {plant_name} @ ({row},{col})")
        return plant_name, row, col

    # 如果没有找到PLANT指令，再检查是否明确包含DO_NOTHING
    # 使用\b确保匹配的是一个独立的单词，而不是其他词的一部分
    if re.search(r'\bDO_NOTHING\b', action_text):
        print("[解析成功]: 从LLM回复中提取到指令 -> DO_NOTHING")
        return None, None, None

    # 如果两种有效指令都没有找到，则解析失败
    print(f"无法从LLM的详细回复中解析出有效指令: '{action_text[:100]}...'") # 只打印前100个字符
    return None, None, None

def perform_click(local_x, local_y):
    """将截图区域的局部坐标转换为屏幕全局坐标并执行点击"""
    global_x = local_x + CAPTURE_OFFSET_X
    global_y = local_y + CAPTURE_OFFSET_Y
    pyautogui.click(global_x, global_y)


def execute_action(plant_name, row, col):
    """
    升级版的执行函数，增加了在种植前检查阳光点击延迟的逻辑
    """
    global last_sun_click_time

    # 【核心修改】在所有操作开始前，检查延迟
    time_since_last_sun_click = time.time() - last_sun_click_time
    if time_since_last_sun_click < MIN_DELAY_AFTER_SUN_CLICK:
        wait_time = MIN_DELAY_AFTER_SUN_CLICK - time_since_last_sun_click
        print(f"[操作延迟]: 检测到最近有阳光收集, 等待 {wait_time:.2f} 秒...")
        time.sleep(wait_time)
    # --- 延迟检查结束 ---

    if plant_name not in DYNAMIC_CARD_COORDS:
        print(f"!!! 错误: 未知的植物名称 '{plant_name}' 或YOLO未能成功识别该卡片。")
        return

    card_x, card_y = DYNAMIC_CARD_COORDS[plant_name]
    grid_x, grid_y = get_pixel_from_grid(row, col)

    if grid_x is None:
        print(f"!!! 错误: 无法计算格子({row},{col})的像素坐标。")
        return

    print(f"==> 执行操作: 在({row},{col})种植 {plant_name}")

    # 执行点击
    perform_click(card_x, card_y)
    time.sleep(0.1)
    perform_click(grid_x, grid_y)


def sun_collector():
    """升级版的阳光收集线程，增加了点击冷却"""
    global last_sun_click_time  # 声明我们将修改全局变量

    while not stop_sun_collector.is_set():
        # 检查是否处于冷却时间内
        if time.time() - last_sun_click_time < SUN_CLICK_COOLDOWN:
            time.sleep(0.1)  # 如果在冷却中，就稍作等待，避免空转占用CPU
            continue

        current_suns_copy = list(suns_on_screen)

        # 只处理一个阳光，然后重新进入循环检查冷却时间
        if current_suns_copy:
            # 找到最左边的阳光优先点击（通常是刚生成的）
            sun_to_click = min(current_suns_copy, key=lambda s: s[0])
            sun_x, sun_y = int(sun_to_click[0]), int(sun_to_click[1])

            perform_click(sun_x, sun_y)

            # 【核心修改】更新全局时间戳
            last_sun_click_time = time.time()

        # 无论是否点击，都稍作休息，降低循环频率
        time.sleep(0.1)

    print("阳光收集线程已停止。")


# --- 7. 主程序入口 ---
def main():
    print("正在加载YOLO模型...")
    model = YOLO(MODEL_PATH)
    class_names = model.names
    print("模型加载成功！")

    tracker = GameStateTracker()

    with mss.mss() as sct:
        monitor = sct.monitors[1]
        capture_region = {
            "top": (monitor["height"] - CAPTURE_HEIGHT) // 2,
            "left": (monitor["width"] - CAPTURE_WIDTH) // 2,
            "width": CAPTURE_WIDTH,
            "height": CAPTURE_HEIGHT

        }
        global CAPTURE_OFFSET_X, CAPTURE_OFFSET_Y
        CAPTURE_OFFSET_X = capture_region['left']
        CAPTURE_OFFSET_Y = capture_region['top']
        print(f"[初始化]: 截图区域偏移量已设置: X={CAPTURE_OFFSET_X}, Y={CAPTURE_OFFSET_Y}")
        if not setup_calibration(sct, capture_region):
            print("校准失败，程序退出。")
            sys.exit()
        print("\n" + "=" * 50)
        print("校准完成！请立即切换到游戏窗口并点击开始。")
        for i in range(5, 0, -1):
            print(f"AI将在 {i} 秒后接管控制...")
            time.sleep(1)
        print("=" * 50 + "\n")
        print("按 'q' 键退出预览窗口并结束程序。")
        print(f"决策逻辑将每 {DECISION_INTERVAL} 秒运行一次。")

        # 启动阳光收集线程
        collector_thread = threading.Thread(target=sun_collector, daemon=True)
        collector_thread.start()
        print("阳光自动收集线程已启动。")

        last_decision_time = 0
        last_loop_time = time.time()

        try:
            while True:
                delta_time = time.time() - last_loop_time
                last_loop_time = time.time()

                frame = np.array(sct.grab(capture_region))[:, :, :3]

                # 实时更新阳光计数 (高频)
                tracker.update_sun_count(frame)

                # 运行YOLO跟踪
                results = model.track(frame, conf=0.45, verbose=False, persist=True)

                # 更新游戏状态
                tracker.update(results, class_names, delta_time)

                # 可视化调试窗口
                annotated_frame = results[0].plot(img=frame.copy())
                cv2.putText(annotated_frame, f"Sun: {tracker.current_sun}", (SUN_REGION[0], SUN_REGION[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("PVZ AI Commander", annotated_frame)

                # --- 这是检查退出的部分 ---
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                # --- 这是决策循环部分，现在它的缩进是正确的 ---
                # 它与上面的 if 语句对齐，都在 while 循环内部
                current_time = time.time()
                if current_time - last_decision_time >= DECISION_INTERVAL:
                    threat_report = analyze_threat(tracker)
                    report = generate_report(tracker, threat_report)

                    print("\n" + "=" * 50)
                    print(f"分析时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
                    print(report)
                    print("=" * 50)

                    action_text = get_llm_decision(LLM_SYSTEM_PROMPT, report)

                    print(f"收到LLM指令: '{action_text}'")

                    plant, r, c = parse_llm_action(action_text)
                    if plant:
                        execute_action(plant, r, c)
                    else:
                        print("==> 执行操作: DO_NOTHING")

                    last_decision_time = time.time()

        finally:
            # 确保在退出时停止后台线程
            print("\n正在关闭程序...")
            stop_sun_collector.set()
            collector_thread.join(timeout=1)
            cv2.destroyAllWindows()
            print("程序已安全退出。")


if __name__ == "__main__":
    main()
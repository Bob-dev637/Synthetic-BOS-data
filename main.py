import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import torch
import torch.nn.functional as F
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from pathlib import Path
import warnings
import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QSlider, QComboBox,
                             QGroupBox, QGridLayout, QTabWidget, QSpinBox, 
                             QDoubleSpinBox, QCheckBox, QProgressBar, QMessageBox,
                             QFileDialog, QTextEdit, QDialog, QDialogButtonBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont
import time
import matplotlib.ticker as ticker
warnings.filterwarnings('ignore')

# 配置中文字体支持
def configure_chinese_font():
    """配置matplotlib中文字体"""
    import matplotlib.font_manager as fm
    
    # 获取系统可用字体
    font_list = [f.name for f in fm.fontManager.ttflist]
    
    # 中文字体优先级列表
    chinese_fonts = [
        'SimHei',           # 黑体
        'Microsoft YaHei',  # 微软雅黑
        'STHeiti',          # 华文黑体
        'WenQuanYi Micro Hei',  # 文泉驿微米黑
        'Noto Sans CJK SC', # 思源黑体
        'Arial Unicode MS', # Arial Unicode
    ]
    
    # 查找可用的中文字体
    available_font = None
    for font in chinese_fonts:
        if font in font_list:
            available_font = font
            break
    
    if available_font is None:
        print("警告: 未找到中文字体，中文可能显示为方块")
        available_font = 'DejaVu Sans'
    else:
        print(f"使用中文字体: {available_font}")
    
    return available_font

# 配置字体
chinese_font = configure_chinese_font()
plt.rcParams['axes.unicode_minus'] = False
# 设置matplotlib参数 - 支持中文显示
plt.rcParams.update({
    'font.size': 9,
    'font.family': ['sans-serif'],
    'font.sans-serif': [chinese_font, 'DejaVu Sans', 'Arial'],
    'axes.unicode_minus': False,  # 解决负号显示问题
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'axes.titlepad': 15,  # 增加标题与图的间距
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.titlesize': 11,
    'text.usetex': False,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.0,
    'svg.fonttype': 'none',  # 确保SVG中文本以文本而非路径保存
})

@dataclass
class TestConfig:
    """测试配置参数"""
    image_size: Tuple[int, int] = (512, 512)
    particle_density: float = 0.05
    particle_size: float = 2.0
    noise_level: float = 0.1
    brightness_variation: float = 0.2
    max_displacement: float = 10.0
    
    # 流场类型
    flow_type: str = "poiseuille"
    reynolds_number: float = 1000.0
    vortex_strength: float = 5.0
    vortex_center_x: float = 0.5
    vortex_center_y: float = 0.5
    
    # 光流算法配置
    flow_method: str = "dis"
    use_gpu: bool = True
    gpu_device: str = "cuda:0"
    
    # 亚像素配置
    subpixel_enabled: bool = True
    subpixel_factor: float = 2.0

class FlowFieldGenerator:
    """流场生成器 - 支持多种流场类型"""
    
    @staticmethod
    def poiseuille_flow(config: TestConfig) -> Tuple[np.ndarray, np.ndarray]:
        """Poiseuille层流场（管道流）"""
        h, w = config.image_size
        y = np.linspace(-1, 1, h)
        
        max_velocity = config.max_displacement 
        u = np.zeros((h, w))
        v = np.zeros((h, w))
        
        for i in range(h):
            u[i, :] = max_velocity * (1 - y[i]**2)
            
        return u, v
    
    @staticmethod
    def vortex_flow(config: TestConfig) -> Tuple[np.ndarray, np.ndarray]:
        """涡流场"""
        h, w = config.image_size
        
        # 涡流中心
        cx = config.vortex_center_x * w
        cy = config.vortex_center_y * h
        
        y, x = np.mgrid[0:h, 0:w]
        
        # 相对于涡流中心的坐标
        dx = x - cx
        dy = y - cy
        
        # 距离
        r = np.sqrt(dx**2 + dy**2)
        r = np.maximum(r, 1.0)  # 避免除零
        
        # 涡流速度 (切向)
        strength = config.vortex_strength
        v_tangent = strength * np.exp(-r / (w * 0.2))
        
        # 转换为笛卡尔坐标
        theta = np.arctan2(dy, dx)
        u = -v_tangent * np.sin(theta)
        v = v_tangent * np.cos(theta)
        
        return u, v
    
    @staticmethod
    def double_vortex_flow(config: TestConfig) -> Tuple[np.ndarray, np.ndarray]:
        """双涡流场"""
        h, w = config.image_size
        
        # 两个涡流中心
        cx1 = w * 0.35
        cy1 = h * 0.5
        cx2 = w * 0.65
        cy2 = h * 0.5
        
        y, x = np.mgrid[0:h, 0:w]
        
        u = np.zeros((h, w))
        v = np.zeros((h, w))
        
        strength = config.vortex_strength
        
        # 第一个涡流 (逆时针)
        dx1 = x - cx1
        dy1 = y - cy1
        r1 = np.sqrt(dx1**2 + dy1**2)
        r1 = np.maximum(r1, 1.0)
        v_tangent1 = strength * np.exp(-r1 / (w * 0.15))
        theta1 = np.arctan2(dy1, dx1)
        u += -v_tangent1 * np.sin(theta1)
        v += v_tangent1 * np.cos(theta1)
        
        # 第二个涡流 (顺时针)
        dx2 = x - cx2
        dy2 = y - cy2
        r2 = np.sqrt(dx2**2 + dy2**2)
        r2 = np.maximum(r2, 1.0)
        v_tangent2 = strength * np.exp(-r2 / (w * 0.15))
        theta2 = np.arctan2(dy2, dx2)
        u += v_tangent2 * np.sin(theta2)
        v += -v_tangent2 * np.cos(theta2)
        
        return u, v
    
    @staticmethod
    def uniform_flow(config: TestConfig) -> Tuple[np.ndarray, np.ndarray]:
        """均匀流场"""
        h, w = config.image_size
        
        velocity = config.max_displacement 
        u = np.full((h, w), velocity)
        v = np.zeros((h, w))
        
        return u, v
    
    @staticmethod
    def shear_flow(config: TestConfig) -> Tuple[np.ndarray, np.ndarray]:
        """剪切流场"""
        h, w = config.image_size
        y = np.linspace(0, 1, h)
        
        max_velocity = config.max_displacement 
        u = np.zeros((h, w))
        v = np.zeros((h, w))
        
        for i in range(h):
            u[i, :] = max_velocity * y[i]
            
        return u, v
    
    @staticmethod
    def taylor_green_vortex(config: TestConfig) -> Tuple[np.ndarray, np.ndarray]:
        """Taylor-Green涡流"""
        h, w = config.image_size
        
        y, x = np.mgrid[0:h, 0:w]
        
        # 归一化坐标
        x_norm = 2 * np.pi * x / w
        y_norm = 2 * np.pi * y / h
        
        strength = config.vortex_strength
        
        u = strength * np.sin(x_norm) * np.cos(y_norm)
        v = -strength * np.cos(x_norm) * np.sin(y_norm)
        
        return u, v
    
    @staticmethod
    def get_flow_field(config: TestConfig) -> Tuple[np.ndarray, np.ndarray]:
        """根据配置获取流场"""
        flow_map = {
            'poiseuille': FlowFieldGenerator.poiseuille_flow,
            'vortex': FlowFieldGenerator.vortex_flow,
            'double_vortex': FlowFieldGenerator.double_vortex_flow,
            'uniform': FlowFieldGenerator.uniform_flow,
            'shear': FlowFieldGenerator.shear_flow,
            'taylor_green': FlowFieldGenerator.taylor_green_vortex,
        }
        
        if config.flow_type in flow_map:
            return flow_map[config.flow_type](config)
        else:
            raise ValueError(f"Unknown flow type: {config.flow_type}")

class SyntheticImageGenerator:
    """合成图像生成器"""
    
    def __init__(self, config: TestConfig):
        self.config = config
        
    def generate_particles(self, num_particles: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """生成随机分布的粒子"""
        h, w = self.config.image_size
        
        x = np.random.uniform(self.config.particle_size, w - self.config.particle_size, num_particles)
        y = np.random.uniform(self.config.particle_size, h - self.config.particle_size, num_particles)
        intensity = np.random.uniform(0.5, 1.0, num_particles)
        
        return x, y, intensity
    
    def render_particles(self, x: np.ndarray, y: np.ndarray, intensity: np.ndarray) -> np.ndarray:
        """渲染粒子到图像"""
        h, w = self.config.image_size
        image = np.zeros((h, w), dtype=np.float32)
        
        particle_size = self.config.particle_size
        sigma = particle_size / 3.0
        
        for px, py, pi in zip(x, y, intensity):
            x_min = max(0, int(px - 2 * particle_size))
            x_max = min(w, int(px + 2 * particle_size))
            y_min = max(0, int(py - 2 * particle_size))
            y_max = min(h, int(py + 2 * particle_size))
            
            if x_max > x_min and y_max > y_min:
                yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
                particle = pi * np.exp(-((xx - px)**2 + (yy - py)**2) / (2 * sigma**2))
                image[y_min:y_max, x_min:x_max] += particle
        
        return np.clip(image, 0, 1)
    
    def apply_displacement(self, x: np.ndarray, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """对粒子应用位移场"""
        h, w = self.config.image_size
        
        x_displaced = x.copy()
        y_displaced = y.copy()
        
        for i in range(len(x)):
            xi, yi = x[i], y[i]
            
            xi_idx = np.clip(int(xi), 0, w - 1)
            yi_idx = np.clip(int(yi), 0, h - 1)
            
            dx = u[yi_idx, xi_idx]
            dy = v[yi_idx, xi_idx]
            
            x_displaced[i] = xi + dx
            y_displaced[i] = yi + dy
        
        # 移除超出边界的粒子
        valid_mask = ((x_displaced >= self.config.particle_size) & 
                     (x_displaced < w - self.config.particle_size) &
                     (y_displaced >= self.config.particle_size) & 
                     (y_displaced < h - self.config.particle_size))
        
        return x_displaced[valid_mask], y_displaced[valid_mask]
    
    def add_noise_and_brightness_variation(self, image: np.ndarray, variation: float) -> np.ndarray:
        """添加噪声和亮度变化"""
        noise = np.random.normal(0, self.config.noise_level, image.shape)
        noisy_image = image + noise
        
        brightness_factor = 1.0 + variation
        modified_image = noisy_image * brightness_factor
        
        return np.clip(modified_image, 0, 1)

class OpticalFlowProcessor:
    """光流计算处理器"""
    
    def __init__(self, config: TestConfig):
        self.config = config
        self.device = torch.device(config.gpu_device if config.use_gpu and torch.cuda.is_available() else "cpu")
        
        if config.flow_method == "dis":
            self.flow_calculator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            self.flow_calculator.setFinestScale(1)
            self.flow_calculator.setGradientDescentIterations(12)
            self.flow_calculator.setPatchSize(6)
            self.flow_calculator.setPatchStride(3)
        else:
            self.flow_params = dict(
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN
            )
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """帧预处理"""
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)
        
        frame_enhanced = cv2.convertScaleAbs(frame, alpha=1.2, beta=10)
        frame_enhanced = cv2.GaussianBlur(frame_enhanced, (3, 3), 0.8)
        
        return frame_enhanced
    
    def compute_optical_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """计算光流"""
        frame1_proc = self.preprocess_frame(frame1)
        frame2_proc = self.preprocess_frame(frame2)
        
        if self.config.subpixel_enabled:
            return self.compute_subpixel_flow(frame1_proc, frame2_proc)
        
        if self.config.flow_method == "dis":
            flow = self.flow_calculator.calc(frame1_proc, frame2_proc, None)
        else:
            flow = cv2.calcOpticalFlowFarneback(frame1_proc, frame2_proc, None, **self.flow_params)
        
        return flow
    
    def compute_subpixel_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """计算亚像素光流"""
        h, w = frame1.shape
        scale = self.config.subpixel_factor
        
        frame1_up = cv2.resize(frame1, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        frame2_up = cv2.resize(frame2, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        
        if self.config.flow_method == "dis":
            flow_up = self.flow_calculator.calc(frame1_up, frame2_up, None)
        else:
            subpixel_params = self.flow_params.copy()
            subpixel_params['winsize'] = max(7, int(subpixel_params['winsize'] * scale * 0.7))
            flow_up = cv2.calcOpticalFlowFarneback(frame1_up, frame2_up, None, **subpixel_params)
        
        flow_down = cv2.resize(flow_up, (w, h), interpolation=cv2.INTER_LINEAR)
        flow_down /= scale
        
        return flow_down
    
    def filter_flow(self, flow: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """光流后处理和过滤"""
        magnitude = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
        
        threshold = max(0.1, np.percentile(magnitude, 75) * 0.1)
        mask = magnitude > threshold
        
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = mask.astype(bool)
        
        filtered_flow = flow.copy()
        filtered_flow[~mask] = 0
        
        filtered_flow[:, :, 0] = cv2.GaussianBlur(filtered_flow[:, :, 0], (3, 3), 0.8)
        filtered_flow[:, :, 1] = cv2.GaussianBlur(filtered_flow[:, :, 1], (3, 3), 0.8)
        
        return filtered_flow, mask

class EvaluationMetrics:
    """评估指标计算"""
    
    @staticmethod
    def calculate_rmse(u_pred: np.ndarray, v_pred: np.ndarray, 
                      u_true: np.ndarray, v_true: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        """计算RMSE"""
        if mask is not None:
            error_u = (u_pred - u_true)[mask]
            error_v = (v_pred - v_true)[mask]
        else:
            error_u = u_pred - u_true
            error_v = v_pred - v_true
        
        mse = np.mean(error_u**2 + error_v**2)
        return np.sqrt(mse)
    
    @staticmethod
    def calculate_mape(u_pred: np.ndarray, v_pred: np.ndarray,
                      u_true: np.ndarray, v_true: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        """计算MAPE"""
        magnitude_true = np.sqrt(u_true**2 + v_true**2)
        magnitude_pred = np.sqrt(u_pred**2 + v_pred**2)
        
        if mask is not None:
            magnitude_true = magnitude_true[mask]
            magnitude_pred = magnitude_pred[mask]
        
        valid_mask = magnitude_true > 1e-6
        if np.sum(valid_mask) == 0:
            return 100.0
        
        relative_error = np.abs(magnitude_pred[valid_mask] - magnitude_true[valid_mask]) / magnitude_true[valid_mask]
        return np.mean(relative_error) * 100

class ProcessingThread(QThread):
    """处理线程"""
    progress = pyqtSignal(int)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    
    def __init__(self, config: TestConfig):
        super().__init__()
        self.config = config
        
    def run(self):
        try:
            # 初始化
            self.progress.emit(10)
            flow_generator = FlowFieldGenerator()
            image_generator = SyntheticImageGenerator(self.config)
            flow_processor = OpticalFlowProcessor(self.config)
            metrics = EvaluationMetrics()
            
            # 生成流场
            self.progress.emit(20)
            u_true, v_true = flow_generator.get_flow_field(self.config)
            
            # 生成图像
            self.progress.emit(30)
            h, w = self.config.image_size
            num_particles = int(h * w * self.config.particle_density)
            
            x_ref, y_ref, intensity = image_generator.generate_particles(num_particles)
            ref_image = image_generator.render_particles(x_ref, y_ref, intensity)
            
            self.progress.emit(40)
            x_def, y_def = image_generator.apply_displacement(x_ref, y_ref, u_true, v_true)
            
            valid_particles = min(len(x_def), len(intensity))
            if valid_particles > 0:
                intensity_def = intensity[:valid_particles]
                x_def = x_def[:valid_particles]
                y_def = y_def[:valid_particles]
                def_image = image_generator.render_particles(x_def, y_def, intensity_def)
            else:
                def_image = np.zeros_like(ref_image)
            
            # 添加噪声
            self.progress.emit(50)
            ref_image_final = image_generator.add_noise_and_brightness_variation(ref_image, 0)
            def_image_final = image_generator.add_noise_and_brightness_variation(def_image, self.config.brightness_variation)
            
            ref_image_8bit = (ref_image_final * 255).astype(np.uint8)
            def_image_8bit = (def_image_final * 255).astype(np.uint8)
            
            # 计算光流
            self.progress.emit(60)
            start_time = time.time()
            flow_computed = flow_processor.compute_optical_flow(ref_image_8bit, def_image_8bit)
            
            self.progress.emit(80)
            flow_filtered, flow_mask = flow_processor.filter_flow(flow_computed)
            processing_time = time.time() - start_time
            
            u_pred = flow_filtered[:, :, 0]
            v_pred = flow_filtered[:, :, 1]
            
            # 计算指标
            self.progress.emit(90)
            valid_region = flow_mask & (np.sqrt(u_true**2 + v_true**2) > 0.1)
            
            rmse = metrics.calculate_rmse(u_pred, v_pred, u_true, v_true, valid_region)
            mape = metrics.calculate_mape(u_pred, v_pred, u_true, v_true, valid_region)
            coverage = np.sum(valid_region) / valid_region.size * 100
            
            self.progress.emit(100)
            
            # 返回结果
            result = {
                'reference_image': ref_image_8bit,
                'deformed_image': def_image_8bit,
                'true_u': u_true,
                'true_v': v_true,
                'predicted_u': u_pred,
                'predicted_v': v_pred,
                'flow_mask': flow_mask,
                'valid_region': valid_region,
                'processing_time': processing_time,
                'metrics': {
                    'rmse': rmse,
                    'mape': mape,
                    'coverage': coverage
                }
            }
            
            self.finished.emit(result)
            
        except Exception as e:
            self.error.emit(str(e))

class MatplotlibCanvas(FigureCanvas):
    """Matplotlib画布"""
    
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)

class BOSTestGUI(QMainWindow):
    """BOS测试系统GUI"""
    
    def __init__(self):
        super().__init__()
        self.config = TestConfig()
        self.current_result = None
        self.processing_thread = None
        
        self.initUI()
        
    def initUI(self):
        """初始化UI"""
        self.setWindowTitle('BOS')
        self.setGeometry(100, 100, 1400, 900)
        
        # 主widget
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        # 主布局
        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)
        
        # 左侧控制面板
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel, stretch=1)
        
        # 右侧显示区域
        display_area = self.create_display_area()
        main_layout.addWidget(display_area, stretch=3)
        
    def create_control_panel(self) -> QWidget:
        """创建控制面板"""
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)
        
        # 标题
        title = QLabel('控制面板')
        title_font = QFont()
        title_font.setBold(True)
        title_font.setPointSize(12)
        title.setFont(title_font)
        layout.addWidget(title)
        
        # 流场类型选择
        flow_group = QGroupBox('流场类型')
        flow_layout = QVBoxLayout()
        
        self.flow_type_combo = QComboBox()
        self.flow_type_combo.addItems([
            '泊肃叶层流',
            '单涡流',
            '双涡流',
            '均匀流',
            '剪切流',
            'Taylor-Green涡流'
        ])
        self.flow_type_combo.currentIndexChanged.connect(self.on_flow_type_changed)
        flow_layout.addWidget(QLabel('流场类型:'))
        flow_layout.addWidget(self.flow_type_combo)
        
        flow_group.setLayout(flow_layout)
        layout.addWidget(flow_group)
        
        # 流场参数
        flow_params_group = QGroupBox('流场参数')
        flow_params_layout = QGridLayout()
        
        # 最大位移
        flow_params_layout.addWidget(QLabel('最大位移:'), 0, 0)
        self.max_disp_spin = QDoubleSpinBox()
        self.max_disp_spin.setRange(1.0, 50.0)
        self.max_disp_spin.setValue(10.0)
        self.max_disp_spin.setSingleStep(1.0)
        flow_params_layout.addWidget(self.max_disp_spin, 0, 1)
        
        # 涡流强度
        flow_params_layout.addWidget(QLabel('涡流强度:'), 1, 0)
        self.vortex_strength_spin = QDoubleSpinBox()
        self.vortex_strength_spin.setRange(1.0, 20.0)
        self.vortex_strength_spin.setValue(5.0)
        self.vortex_strength_spin.setSingleStep(0.5)
        flow_params_layout.addWidget(self.vortex_strength_spin, 1, 1)
        
        # 涡流中心X
        flow_params_layout.addWidget(QLabel('涡流中心X:'), 2, 0)
        self.vortex_x_spin = QDoubleSpinBox()
        self.vortex_x_spin.setRange(0.0, 1.0)
        self.vortex_x_spin.setValue(0.5)
        self.vortex_x_spin.setSingleStep(0.1)
        flow_params_layout.addWidget(self.vortex_x_spin, 2, 1)
        
        # 涡流中心Y
        flow_params_layout.addWidget(QLabel('涡流中心Y:'), 3, 0)
        self.vortex_y_spin = QDoubleSpinBox()
        self.vortex_y_spin.setRange(0.0, 1.0)
        self.vortex_y_spin.setValue(0.5)
        self.vortex_y_spin.setSingleStep(0.1)
        flow_params_layout.addWidget(self.vortex_y_spin, 3, 1)
        
        flow_params_group.setLayout(flow_params_layout)
        layout.addWidget(flow_params_group)
        
        # 粒子参数
        particle_group = QGroupBox('粒子参数')
        particle_layout = QGridLayout()
        
        # 粒子密度
        particle_layout.addWidget(QLabel('粒子密度:'), 0, 0)
        self.density_spin = QDoubleSpinBox()
        self.density_spin.setRange(0.01, 0.2)
        self.density_spin.setValue(0.05)
        self.density_spin.setSingleStep(0.01)
        self.density_spin.setDecimals(3)
        particle_layout.addWidget(self.density_spin, 0, 1)
        
        # 粒子大小
        particle_layout.addWidget(QLabel('粒子大小:'), 1, 0)
        self.particle_size_spin = QDoubleSpinBox()
        self.particle_size_spin.setRange(0.5, 5.0)
        self.particle_size_spin.setValue(2.0)
        self.particle_size_spin.setSingleStep(0.5)
        particle_layout.addWidget(self.particle_size_spin, 1, 1)
        
        particle_group.setLayout(particle_layout)
        layout.addWidget(particle_group)
        
        # 图像质量参数
        quality_group = QGroupBox('图像质量')
        quality_layout = QGridLayout()
        
        # 噪声水平
        quality_layout.addWidget(QLabel('噪声水平:'), 0, 0)
        self.noise_spin = QDoubleSpinBox()
        self.noise_spin.setRange(0.0, 0.5)
        self.noise_spin.setValue(0.1)
        self.noise_spin.setSingleStep(0.05)
        quality_layout.addWidget(self.noise_spin, 0, 1)
        
        # 亮度变化
        quality_layout.addWidget(QLabel('亮度变化:'), 1, 0)
        self.brightness_spin = QDoubleSpinBox()
        self.brightness_spin.setRange(0.0, 0.5)
        self.brightness_spin.setValue(0.2)
        self.brightness_spin.setSingleStep(0.05)
        quality_layout.addWidget(self.brightness_spin, 1, 1)
        
        quality_group.setLayout(quality_layout)
        layout.addWidget(quality_group)
        
        # 光流算法
        algorithm_group = QGroupBox('光流算法')
        algorithm_layout = QVBoxLayout()
        
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems(['DIS算法', 'Farneback算法'])
        algorithm_layout.addWidget(QLabel('算法选择:'))
        algorithm_layout.addWidget(self.algorithm_combo)
        
        self.subpixel_check = QCheckBox('启用亚像素')
        self.subpixel_check.setChecked(True)
        algorithm_layout.addWidget(self.subpixel_check)
        
        self.gpu_check = QCheckBox('使用GPU加速')
        self.gpu_check.setChecked(torch.cuda.is_available())
        self.gpu_check.setEnabled(torch.cuda.is_available())
        algorithm_layout.addWidget(self.gpu_check)
        
        algorithm_group.setLayout(algorithm_layout)
        layout.addWidget(algorithm_group)
        
        # 进度条
        self.progress_bar = QProgressBar()
        layout.addWidget(self.progress_bar)
        
        # 按钮
        button_layout = QVBoxLayout()
        
        self.run_button = QPushButton('开始分析')
        self.run_button.clicked.connect(self.run_analysis)
        button_layout.addWidget(self.run_button)
        
        self.export_button = QPushButton('导出结果')
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        button_layout.addWidget(self.export_button)
        
        layout.addLayout(button_layout)
        
        # 结果显示
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setMaximumHeight(150)
        layout.addWidget(QLabel('分析结果:'))
        layout.addWidget(self.results_text)
        
        layout.addStretch()
        
        return panel
    
    def create_display_area(self) -> QWidget:
        """创建显示区域"""
        display = QWidget()
        layout = QVBoxLayout()
        display.setLayout(layout)
        
        # 标签页
        self.tabs = QTabWidget()
        
        # Tab 1: 四图对比 (2x2布局)
        main_tab = QWidget()
        main_layout = QGridLayout()
        main_layout.setSpacing(10)  # 设置间距
        
        # 创建4个画布 - 调整大小适应2x2布局
        self.ref_canvas = MatplotlibCanvas(width=5, height=4.5)
        self.def_canvas = MatplotlibCanvas(width=5, height=4.5)
        self.true_flow_canvas = MatplotlibCanvas(width=5, height=4.5)
        self.pred_flow_canvas = MatplotlibCanvas(width=5, height=4.5)
        
        # 2x2布局
        main_layout.addWidget(self.ref_canvas, 0, 0)
        main_layout.addWidget(self.def_canvas, 0, 1)
        main_layout.addWidget(self.true_flow_canvas, 1, 0)
        main_layout.addWidget(self.pred_flow_canvas, 1, 1)
        
        main_tab.setLayout(main_layout)
        self.tabs.addTab(main_tab, '结果对比')
        
        # Tab 2: 数据分析
        analysis_tab = QWidget()
        analysis_layout = QVBoxLayout()
        
        self.analysis_canvas = MatplotlibCanvas(width=10, height=7)
        analysis_layout.addWidget(self.analysis_canvas)
        
        analysis_tab.setLayout(analysis_layout)
        self.tabs.addTab(analysis_tab, '数据分析')
        
        layout.addWidget(self.tabs)
        
        return display
    
    def on_flow_type_changed(self, index):
        """流场类型改变"""
        # 根据流场类型启用/禁用相关参数
        is_vortex = index in [1, 2, 5]  # Single Vortex, Double Vortex, Taylor-Green
        
        self.vortex_strength_spin.setEnabled(is_vortex)
        self.vortex_x_spin.setEnabled(index == 1)  # 只有单涡流需要设置中心
        self.vortex_y_spin.setEnabled(index == 1)
    
    def update_config(self):
        """更新配置"""
        flow_types = ['poiseuille', 'vortex', 'double_vortex', 'uniform', 'shear', 'taylor_green']
        
        self.config.flow_type = flow_types[self.flow_type_combo.currentIndex()]
        self.config.max_displacement = self.max_disp_spin.value()
        self.config.vortex_strength = self.vortex_strength_spin.value()
        self.config.vortex_center_x = self.vortex_x_spin.value()
        self.config.vortex_center_y = self.vortex_y_spin.value()
        
        self.config.particle_density = self.density_spin.value()
        self.config.particle_size = self.particle_size_spin.value()
        
        self.config.noise_level = self.noise_spin.value()
        self.config.brightness_variation = self.brightness_spin.value()
        
        self.config.flow_method = 'dis' if self.algorithm_combo.currentIndex() == 0 else 'farneback'
        self.config.subpixel_enabled = self.subpixel_check.isChecked()
        self.config.use_gpu = self.gpu_check.isChecked()
    
    def run_analysis(self):
        """运行分析"""
        self.update_config()
        
        # 禁用按钮
        self.run_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.progress_bar.setValue(0)
        
        # 启动处理线程
        self.processing_thread = ProcessingThread(self.config)
        self.processing_thread.progress.connect(self.update_progress)
        self.processing_thread.finished.connect(self.on_processing_finished)
        self.processing_thread.error.connect(self.on_processing_error)
        self.processing_thread.start()
    
    def update_progress(self, value):
        """更新进度"""
        self.progress_bar.setValue(value)
    
    def on_processing_finished(self, result):
        """处理完成"""
        self.current_result = result
        
        # 更新显示
        self.update_displays(result)
        
        # 显示结果
        metrics = result['metrics']
        results_text = f"""
处理时间: {result['processing_time']:.3f}秒

评估指标:
  RMSE: {metrics['rmse']:.4f} 像素
  MAPE: {metrics['mape']:.2f}%
  有效覆盖率: {metrics['coverage']:.1f}%
"""
        self.results_text.setText(results_text)
        
        # 重新启用按钮
        self.run_button.setEnabled(True)
        self.export_button.setEnabled(True)
        self.progress_bar.setValue(100)
    
    def on_processing_error(self, error_msg):
        """处理错误"""
        QMessageBox.critical(self, '错误', f'处理失败:\n{error_msg}')
        self.run_button.setEnabled(True)
        self.progress_bar.setValue(0)
    
    def update_displays(self, result):
        """更新所有显示"""
        # 1. 参考图像（左上）
        self.ref_canvas.fig.clear()
        ax1 = self.ref_canvas.fig.add_subplot(111)
        ax1.imshow(result['reference_image'], cmap='gray')
        ax1.set_title('参考图像', fontsize=12, fontweight='bold', pad=10)
        ax1.axis('off')
        self.ref_canvas.fig.tight_layout()
        self.ref_canvas.draw()
        
        # 2. 变形图像（右上）
        self.def_canvas.fig.clear()
        ax2 = self.def_canvas.fig.add_subplot(111)
        ax2.imshow(result['deformed_image'], cmap='gray')
        ax2.set_title('变形图像', fontsize=12, fontweight='bold', pad=10)
        ax2.axis('off')
        self.def_canvas.fig.tight_layout()
        self.def_canvas.draw()
        
        # 流场数据
        u_true, v_true = result['true_u'], result['true_v']
        u_pred, v_pred = result['predicted_u'], result['predicted_v']
        
        vel_mag_true = np.sqrt(u_true**2 + v_true**2)
        vel_mag_pred = np.sqrt(u_pred**2 + v_pred**2)
        
        vmax = max(vel_mag_true.max(), vel_mag_pred.max())
        
        # 3. 真值速度场（左下）
        self.true_flow_canvas.fig.clear()
        ax3 = self.true_flow_canvas.fig.add_subplot(111)
        im1 = ax3.imshow(vel_mag_true, cmap='jet', vmin=0, vmax=vmax)
        ax3.set_title('真值速度场', fontsize=12, fontweight='bold', pad=10)
        ax3.axis('off')
        cbar1 = self.true_flow_canvas.fig.colorbar(im1, ax=ax3, fraction=0.046, pad=0.04)
        cbar1.set_label('速度 (像素)', fontsize=9)
        self.true_flow_canvas.fig.tight_layout()
        self.true_flow_canvas.draw()
        
        # 4. 预测速度场（右下）
        self.pred_flow_canvas.fig.clear()
        ax4 = self.pred_flow_canvas.fig.add_subplot(111)
        im2 = ax4.imshow(vel_mag_pred, cmap='jet', vmin=0, vmax=vmax)
        ax4.set_title('预测速度场', fontsize=12, fontweight='bold', pad=10)
        ax4.axis('off')
        cbar2 = self.pred_flow_canvas.fig.colorbar(im2, ax=ax4, fraction=0.046, pad=0.04)
        cbar2.set_label('速度 (像素)', fontsize=9)
        self.pred_flow_canvas.fig.tight_layout()
        self.pred_flow_canvas.draw()
        
        # 分析图
        self.update_analysis_plot(result)
    
    def update_analysis_plot(self, result):
        """更新分析图"""
        self.analysis_canvas.fig.clear()
        
        u_true, v_true = result['true_u'], result['true_v']
        u_pred, v_pred = result['predicted_u'], result['predicted_v']
        
        vel_mag_true = np.sqrt(u_true**2 + v_true**2)
        vel_mag_pred = np.sqrt(u_pred**2 + v_pred**2)
        
        h, w = u_true.shape
        
        # 创建子图
        ax1 = self.analysis_canvas.fig.add_subplot(221)
        ax2 = self.analysis_canvas.fig.add_subplot(222)
        ax3 = self.analysis_canvas.fig.add_subplot(223)
        ax4 = self.analysis_canvas.fig.add_subplot(224)
        
        # 1. 水平中心线剖面
        center_y = h // 2
        x_coords = np.arange(w)
        
        true_profile = v_true[center_y, :]
        pred_profile = v_pred[center_y, :]
        
        ax1.scatter(x_coords[::8], true_profile[::8], c='blue', s=15, alpha=0.7, label='真值')
        ax1.plot(x_coords, pred_profile, 'r-', linewidth=1.5, label='预测值', alpha=0.8)
        ax1.set_xlabel('X坐标 (像素)')
        ax1.set_ylabel('速度 (像素)')
        ax1.set_title('水平中心线速度剖面')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{abs(x):g}'))
        # 2. 垂直中心线剖面
        center_x = w // 2
        y_coords = np.arange(h)
        
        true_v_profile = u_true[:, center_x]
        pred_v_profile = u_pred[:, center_x]
        
        ax2.scatter(true_v_profile[::8], y_coords[::8], c='green', s=15, alpha=0.7, label='真值')
        ax2.plot(pred_v_profile, y_coords, 'b-', linewidth=1.5, label='预测值', alpha=0.8)
        ax2.set_xlabel('速度 (像素)')
        ax2.set_ylabel('Y坐标 (像素)')
        ax2.set_title('垂直中心线速度剖面')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{abs(x):g}'))
        # 3. 误差分布
        error_u = u_pred - u_true
        error_v = v_pred - v_true
        velocity_error = np.sqrt(error_u**2 + error_v**2)
        
        if 'valid_region' in result:
            velocity_error = velocity_error[result['valid_region']]
        
        errors_flat = velocity_error.flatten()
        errors_flat = errors_flat[~np.isnan(errors_flat)]
        
        if len(errors_flat) > 0:
            ax3.hist(errors_flat, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')
            mean_error = np.mean(errors_flat)
            ax3.axvline(mean_error, color='red', linestyle='--', linewidth=2, label=f'平均值: {mean_error:.3f}')
            ax3.set_xlabel('速度误差 (像素)')
            ax3.set_ylabel('密度')
            ax3.set_title('误差分布直方图')
            ax3.legend(fontsize=8)
            ax3.grid(True, alpha=0.3)
        
        # 4. 误差空间分布
        error_map = np.sqrt(error_u**2 + error_v**2)
        im = ax4.imshow(error_map, cmap='hot')
        ax4.set_title('误差空间分布')
        ax4.axis('off')
        self.analysis_canvas.fig.colorbar(im, ax=ax4, fraction=0.046)
        
        self.analysis_canvas.fig.tight_layout()
        self.analysis_canvas.draw()
    
    def export_figures_no_title(self, export_path: Path, formats: List[str]):
        """导出无标题的图像（主要结果图和分析图）"""
        result = self.current_result
        u_true, v_true = result['true_u'], result['true_v']
        u_pred, v_pred = result['predicted_u'], result['predicted_v']
        
        vel_mag_true = np.sqrt(u_true**2 + v_true**2)
        vel_mag_pred = np.sqrt(u_pred**2 + v_pred**2)
        vmax = max(vel_mag_true.max(), vel_mag_pred.max())
        h, w = u_true.shape
        
        # DPI设置
        dpi_settings = {
            'png': 300,
            'jpg': 300,
            'svg': 100,
            'pdf': 100,
            'eps': 100
        }
        
        # 1. 参考图像（无标题）
        for fmt in formats:
            fig, ax = plt.subplots(figsize=(6, 6), facecolor='white')
            # 确保图像正确显示
            img_data = result['reference_image']
            ax.imshow(img_data, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            ax.axis('off')
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            fig.savefig(export_path / f'参考图像.{fmt}', format=fmt, dpi=dpi_settings[fmt], 
                       bbox_inches='tight', pad_inches=0.01, facecolor='white', edgecolor='none')
            plt.close(fig)
        
        # 2. 变形图像（无标题）
        for fmt in formats:
            fig, ax = plt.subplots(figsize=(6, 6), facecolor='white')
            img_data = result['deformed_image']
            ax.imshow(img_data, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            ax.axis('off')
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            fig.savefig(export_path / f'变形图像.{fmt}', format=fmt, dpi=dpi_settings[fmt], 
                       bbox_inches='tight', pad_inches=0.01, facecolor='white', edgecolor='none')
            plt.close(fig)
        
        # 3. 真值速度场（无标题，带颜色条）
        for fmt in formats:
            fig, ax = plt.subplots(figsize=(6.5, 6), facecolor='white')
            im = ax.imshow(vel_mag_true, cmap='jet', vmin=0, vmax=vmax)
            ax.axis('off')
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('速度 (像素)', fontsize=10)
            fig.tight_layout()
            fig.savefig(export_path / f'真值速度场.{fmt}', format=fmt, dpi=dpi_settings[fmt], 
                       bbox_inches='tight', facecolor='white')
            plt.close(fig)
        
        # 4. 预测速度场（无标题，带颜色条）
        for fmt in formats:
            fig, ax = plt.subplots(figsize=(6.5, 6), facecolor='white')
            im = ax.imshow(vel_mag_pred, cmap='jet', vmin=0, vmax=vmax)
            ax.axis('off')
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('速度 (像素)', fontsize=10)
            fig.tight_layout()
            fig.savefig(export_path / f'预测速度场.{fmt}', format=fmt, dpi=dpi_settings[fmt], 
                       bbox_inches='tight', facecolor='white')
            plt.close(fig)
        
        # === 分析图（无标题版本）===
        
        # 5. 水平中心线剖面（无标题）
        for fmt in formats:
            fig, ax = plt.subplots(figsize=(8, 5), facecolor='white')
            center_y = h // 2
            x_coords = np.arange(w)
            true_profile = v_true[center_y, :]
            pred_profile = v_pred[center_y, :]
            
            ax.scatter(x_coords[::8], true_profile[::8], c='green', s=15, alpha=0.7, label='真值')
            ax.plot(x_coords, pred_profile, 'b-', linewidth=1.5, label='预测值', alpha=0.8)
            ax.set_xlabel('X坐标 (像素)', fontsize=11)
            ax.set_ylabel('速度 (像素)', fontsize=11)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_facecolor('white')
            ax.spines['top'].set_visible(True)    # 显示上边框
            ax.spines['right'].set_visible(True)  # 显示右边框
            ax.spines['bottom'].set_visible(True) # 显示下边框
            ax.spines['left'].set_visible(True)   # 显示左边框
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{abs(x):g}'))
            fig.tight_layout()
            fig.savefig(export_path / f'分析图_水平剖面.{fmt}', format=fmt, dpi=dpi_settings[fmt], 
                       bbox_inches='tight', facecolor='white')
            plt.close(fig)
          
        # 6. 垂直中心线剖面（无标题）
        for fmt in formats:
            fig, ax = plt.subplots(figsize=(5, 8), facecolor='white')
            center_x = w // 2
            y_coords = np.arange(h)
            true_v_profile = u_true[:, center_x]
            pred_v_profile = u_pred[:, center_x]
            
            ax.scatter(true_v_profile[::8], y_coords[::8], c='green', s=15, alpha=0.7, label='真值')
            ax.plot(pred_v_profile, y_coords, 'b-', linewidth=1.5, label='预测值', alpha=0.8)
            ax.set_xlabel('V (px/s)', fontsize=11)
            ax.set_ylabel('Y (pixels)', fontsize=11)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_facecolor('white')
            ax.spines['top'].set_visible(True)    # 显示上边框
            ax.spines['right'].set_visible(True)  # 显示右边框
            ax.spines['bottom'].set_visible(True) # 显示下边框
            ax.spines['left'].set_visible(True)   # 显示左边框
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{abs(x):g}'))
            fig.tight_layout()
            fig.savefig(export_path / f'分析图_垂直剖面.{fmt}', format=fmt, dpi=dpi_settings[fmt], 
                       bbox_inches='tight', facecolor='white')
            plt.close(fig)
           
        # 7. 误差分布直方图（无标题）
        for fmt in formats:
            fig, ax = plt.subplots(figsize=(8, 5), facecolor='white')
            error_u = u_pred - u_true
            error_v = v_pred - v_true
            velocity_error = np.sqrt(error_u**2 + error_v**2)
            
            if 'valid_region' in result:
                velocity_error = velocity_error[result['valid_region']]
            
            errors_flat = velocity_error.flatten()
            errors_flat = errors_flat[~np.isnan(errors_flat)]
            
            if len(errors_flat) > 0:
                ax.hist(errors_flat, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')
                x_limit = np.percentile(errors_flat, 99.99)
                ax.set_xlim(0, x_limit * 1.15)
                mean_error = np.mean(errors_flat)
                ax.axvline(mean_error, color='red', linestyle='--', linewidth=2, label=f'平均值: {mean_error:.3f}')
                ax.set_xlabel('速度误差 (像素)', fontsize=11)
                ax.set_ylabel('密度', fontsize=11)
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
            ax.set_facecolor('white')
            ax.spines['top'].set_visible(True)    # 显示上边框
            ax.spines['right'].set_visible(True)  # 显示右边框
            ax.spines['bottom'].set_visible(True) # 显示下边框
            ax.spines['left'].set_visible(True)   # 显示左边框
            fig.tight_layout()
            fig.savefig(export_path / f'分析图_误差分布.{fmt}', format=fmt, dpi=dpi_settings[fmt], 
                       bbox_inches='tight', facecolor='white')
            plt.close(fig)
        
        # 8. 误差空间分布（无标题）
        for fmt in formats:
            fig, ax = plt.subplots(figsize=(7, 6), facecolor='white')
            error_map = np.sqrt(error_u**2 + error_v**2)
            im = ax.imshow(error_map, cmap='hot')
            ax.axis('off')
            fig.colorbar(im, ax=ax, fraction=0.046)
            fig.tight_layout()
            fig.savefig(export_path / f'分析图_误差空间分布.{fmt}', format=fmt, dpi=dpi_settings[fmt], 
                       bbox_inches='tight', facecolor='white')
            plt.close(fig)
    
    def export_results(self):
        """导出结果（带格式选择对话框）"""
        if self.current_result is None:
            QMessageBox.warning(self, '警告', '没有可导出的结果！')
            return
        
        # 创建格式选择对话框
        dialog = QDialog(self)
        dialog.setWindowTitle('选择导出格式')
        dialog.setMinimumWidth(400)
        dialog_layout = QVBoxLayout()
        
        # 图像格式选择组
        format_group = QGroupBox('图像导出格式 (可多选)')
        format_layout = QVBoxLayout()
        
        format_png = QCheckBox('PNG - 便携式网络图形 (推荐用于位图，无损压缩)')
        format_png.setChecked(True)
        format_svg = QCheckBox('SVG - 可缩放矢量图形 (推荐用于矢量图，可编辑)')
        format_svg.setChecked(True)
        format_pdf = QCheckBox('PDF - 便携式文档格式 (适合打印和文档)')
        format_pdf.setChecked(False)
        format_eps = QCheckBox('EPS - 封装PostScript (适合出版和LaTeX)')
        format_eps.setChecked(False)
        format_jpg = QCheckBox('JPG - JPEG压缩格式 (适合网页，有损压缩)')
        format_jpg.setChecked(False)
        
        format_layout.addWidget(format_png)
        format_layout.addWidget(format_svg)
        format_layout.addWidget(format_pdf)
        format_layout.addWidget(format_eps)
        format_layout.addWidget(format_jpg)
        
        format_group.setLayout(format_layout)
        dialog_layout.addWidget(format_group)
        
        # 数据导出选项
        data_group = QGroupBox('数据导出选项')
        data_layout = QVBoxLayout()
        
        export_raw_images = QCheckBox('导出原始图像数据 (PNG位图)')
        export_raw_images.setChecked(True)
        export_flow_data = QCheckBox('导出流场数据 (NumPy .npy格式)')
        export_flow_data.setChecked(True)
        export_metrics = QCheckBox('导出评估指标 (JSON格式)')
        export_metrics.setChecked(True)
        
        data_layout.addWidget(export_raw_images)
        data_layout.addWidget(export_flow_data)
        data_layout.addWidget(export_metrics)
        
        data_group.setLayout(data_layout)
        dialog_layout.addWidget(data_group)
        
        # 说明文字
        note_label = QLabel('注意: 导出的图像均不含标题，方便您自行添加')
        note_label.setStyleSheet('color: #666; font-style: italic;')
        dialog_layout.addWidget(note_label)
        
        # 按钮
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        dialog_layout.addWidget(buttons)
        
        dialog.setLayout(dialog_layout)
        
        if dialog.exec_() != QDialog.Accepted:
            return
        
        # 获取选择的格式
        selected_formats = []
        if format_png.isChecked():
            selected_formats.append('png')
        if format_svg.isChecked():
            selected_formats.append('svg')
        if format_pdf.isChecked():
            selected_formats.append('pdf')
        if format_eps.isChecked():
            selected_formats.append('eps')
        if format_jpg.isChecked():
            selected_formats.append('jpg')
        
        if not selected_formats and not export_raw_images.isChecked() and not export_flow_data.isChecked() and not export_metrics.isChecked():
            QMessageBox.warning(self, '警告', '请至少选择一种导出格式或数据类型！')
            return
        
        # 选择导出目录
        export_dir = QFileDialog.getExistingDirectory(self, '选择导出目录')
        if not export_dir:
            return
        
        try:
            export_path = Path(export_dir)
            exported_items = []
            
            # 保存原始图像为PNG（位图数据）
            if export_raw_images.isChecked():
                cv2.imwrite(str(export_path / '参考图像_原始数据.png'), self.current_result['reference_image'])
                cv2.imwrite(str(export_path / '变形图像_原始数据.png'), self.current_result['deformed_image'])
                exported_items.append('原始图像数据(PNG)')
            
            # 保存流场数据
            if export_flow_data.isChecked():
                np.save(export_path / '真值_u.npy', self.current_result['true_u'])
                np.save(export_path / '真值_v.npy', self.current_result['true_v'])
                np.save(export_path / '预测_u.npy', self.current_result['predicted_u'])
                np.save(export_path / '预测_v.npy', self.current_result['predicted_v'])
                exported_items.append('流场数据(.npy)')
            
            # 保存指标
            if export_metrics.isChecked():
                import json
                with open(export_path / '评估指标.json', 'w', encoding='utf-8') as f:
                    json.dump(self.current_result['metrics'], f, indent=2, ensure_ascii=False)
                exported_items.append('评估指标(.json)')
            
            # 导出可视化图表（无标题版本）
            if selected_formats:
                self.export_figures_no_title(export_path, selected_formats)
                format_str = ', '.join([f.upper() for f in selected_formats])
                exported_items.append(f'可视化图表 - 无标题({format_str})')
            
            exported_list = '\n• '.join(exported_items)
            QMessageBox.information(self, '导出成功', 
                f'结果已导出到:\n{export_path}\n\n导出内容:\n• {exported_list}\n\n所有图表均不含标题，您可以根据需要自行添加。')
            
        except Exception as e:
            import traceback
            QMessageBox.critical(self, '导出错误', f'导出失败:\n{str(e)}\n\n{traceback.format_exc()}')

def main():
    """主函数"""
    app = QApplication(sys.argv)
    
    # 设置应用样式
    app.setStyle('Fusion')
    
    # 创建主窗口
    window = BOSTestGUI()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
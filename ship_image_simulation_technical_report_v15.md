# 舰船模型图片仿真生成技术报告

**基于舰船模型图片嵌入海面背景和大气效果，仿真生成不同距离、视角和移动速度的图片序列**

---

## 1 概述

### 1.1 问题定义

给定舰船模型图片（可见光或红外波段），将其嵌入真实/仿真海面背景，叠加大气传输与湍流退化效应，生成不同观测距离、不同视角和不同舰船移动速度条件下的图片序列。该仿真 pipeline 可用于：

- 红外/可见光舰船检测算法的训练数据增强
- 舰船成像系统性能评估（探测距离、识别率随距离的变化）
- 不同气象条件、海况下的目标可见性分析

### 1.2 仿真 Pipeline 总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                    舰船图像仿真 Pipeline                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐                                                   │
│  │ 1. 舰船目标建模 │ ──→ 舰船辐射/外观特征 (温度分布/反射率)           │
│  └──────────────┘                                                   │
│       │                                                             │
│       ▼                                                             │
│  ┌──────────────┐                                                   │
│  │ 2. 视角变换    │ ──→ 目标在不同方位角/俯仰角下的投影                │
│  └──────────────┘                                                   │
│       │                                                             │
│       ▼                                                             │
│  ┌──────────────┐                                                   │
│  │ 3. 大气传播    │ ──→ 距离相关的大气透过率衰减                       │
│  │   (透射衰减)  │   大气路径辐射叠加                                   │
│  └──────────────┘                                                   │
│       │                                                             │
│       ▼                                                             │
│  ┌──────────────┐                                                   │
│  │ 4. 湍流退化    │ ──→ 相位屏法 / 湍流点扩散函数                      │
│  │              │   闪烁、模糊、图像抖动                               │
│  └──────────────┘                                                   │
│       │                                                             │
│       ▼                                                             │
│  ┌──────────────┐                                                   │
│  │ 5. 海面背景    │ ──→ 海面杂波、波浪动态、天空反射                    │
│  │   合成        │   目标与背景辐射/强度叠加                            │
│  └──────────────┘                                                   │
│       │                                                             │
│       ▼                                                             │
│  ┌──────────────┐                                                   │
│  │ 6. 传感器退化  │ ──→ 噪声、MTF、分辨率限制、量化                     │
│  │              │   运动模糊 (速度相关)                                │
│  └──────────────┘                                                   │
│       │                                                             │
│       ▼                                                             │
│  ┌──────────────┐                                                   │
│  │ 7. 序列生成    │ ──→ 不同参数组合下的连续帧序列                     │
│  └──────────────┘                                                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2 舰船目标建模

### 2.1 红外波段目标建模

舰船红外辐射特征由以下分量构成：

| 分量 | 物理来源 | 建模方法 |
|------|----------|----------|
| **内部热源** | 发动机进气/排气、加热舱室 | 热传导方程 + CFD 耦合 |
| **皮肤加热** | 太阳辐射反射 + 对流换热 | 表面能量平衡方程 |
| **天空/海面反射** | 天空辐射反射、海面辐射反射 | BRDF + 背景辐射模型 |
| **排气羽流** | 发动机排气高温气体 | 羽流轨迹 + IR 发射模型 |
| **尾迹** | 船体搅动海水产生的尾流 | 海温异常模型 |

**辐射建模方程：**

在红外波段 (3-5μm, 8-12μm)，舰船表面在观测方向的辐射亮度为：

$$L_{\text{ship}} = \epsilon \cdot L_{\text{body}}(T) + \rho_{\text{sky}} \cdot L_{\text{sky}} + \rho_{\text{sea}} \cdot L_{\text{sea}} + L_{\text{plume}}$$

其中：
- $\epsilon$ 为表面发射率
- $L_{\text{body}}(T)$ 为 Planck 黑体辐射
- $\rho_{\text{sky}}$、$\rho_{\text{sea}}$ 为方向反射率
- $L_{\text{plume}}$ 为排气羽流辐射

**关键参考：**
- **ShipIR/NTCS** (W.R. Davis)：NATO 标准舰船红外特征仿真工具，包含 MODTRAN4 大气传播、复杂海面反射模型、3D CAD 热传导模型和排气羽流模型 [2,3,4]
- **BP-ERMCM** (海军工程大学, 2026)：使用 BP 神经网络耦合有效辐射蒙特卡罗方法，实现高精度多视角舰船红外仿真 [1]
- **BRDF 测量驱动** (GWU)：使用实测双向反射分布函数数据进行 IR 特征预测 [5]

### 2.2 可见光波段目标建模

可见光波段舰船外观主要由以下因素决定：

- **表面反射率**：舰船涂装颜色、材质反射特性
- **光照条件**：太阳角度、云量、天空散射光
- **视角依赖**：不同视角下可见结构不同

对于可见光仿真，通常使用 3D 渲染引擎（如 Blender、Unreal Engine）配合物理光照模型（PBR），或者基于 StyleGAN2 生成。

**关键参考：**
- **RS-ISP** (IEEE TGRS, 2023)：物理噪声引导的遥感图像合成网络，copy-paste + 调和模型 [6]
- **VAIS 数据集**：舰船热/可见光配对图像，可用于跨模态翻译训练

### 2.3 模型图片到仿真数据的预处理

如果已有舰船模型图片（2D），需要：

1. **分割**：提取舰船目标与背景
2. **辐射标定**（红外）：将图像灰度值映射为绝对辐射亮度
3. **视角归一化**：确定参考视角，作为后续视角变换的基础

---

## 3 视角变换与多视角生成

### 3.1 视角参数化

| 参数 | 符号 | 范围 | 说明 |
|------|------|------|------|
| 方位角 | $\phi$ | [0°, 360°] | 舰船相对传感器的水平角度 |
| 俯仰角 | $\theta$ | [-10°, 90°] | 传感器相对海平面的高度角 |
| 滚转角 | $\psi$ | [0°, 360°] | 舰船自身偏航/横摇/纵摇 |

### 3.2 2D 视角变换方法

- **基于 3D 模型**：从 3D CAD 模型直接渲染不同视角（ShipIR 方法）
- **基于图像变换**：
  - **透视变换**：对已知姿态的图像进行仿射/透视变换
  - **自监督学习**：使用自编码器学习视角不变的表示
- **基于 GAN**：训练条件生成模型，输入目标姿态参数输出对应视角图像

### 3.3 船舶姿态运动模型

实际海上舰船的运动包括：

- **横摇** (Roll)：周期约 8-15s，幅度 2-8°
- **纵摇** (Pitch)：周期约 6-10s，幅度 1-5°
- **垂荡** (Heave)：周期约 4-8s，幅度 0.5-2m

这些运动影响目标的投影形状和在画面中的位置。

---

## 4 大气传播效应

### 4.1 大气透过率衰减

大气对红外/可见光的衰减由分子吸收和气溶胶散射决定：

$$L_{\text{at}}(R) = L_{\text{ship}} \cdot \tau(R) + L_{\text{path}}(R)$$

其中：
- $\tau(R) = \exp\left(-\int_0^R \alpha_{\text{ext}}(r) dr\right)$ 为大气透过率
- $\alpha_{\text{ext}}$ 为消光系数（吸收 + 散射）
- $L_{\text{path}}(R)$ 为大气路径辐射

**距离对探测的影响：**

| 距离范围 | 透过率特征 | 主要衰减机制 |
|----------|-----------|-------------|
| < 1 km | $\tau > 0.8$ | 气溶胶散射为主 |
| 1-5 km | $\tau = 0.3-0.8$ | 气溶胶 + 水汽吸收 |
| 5-10 km | $\tau = 0.1-0.3$ | 水汽吸收峰显著 |
| > 10 km | $\tau < 0.1$ | 目标对比度大幅下降 |

**工具：**
- **MODTRAN** (MODel of TRANsport)：最广泛使用的大气辐射传输模型，支持 0.2-50μm 光谱范围，输入气象参数输出透过率和路径辐射
- **6S**：可见光/近红外大气辐射传输模型
- **FLTK** (FLIR Targeting Knowledge)：针对 IR 成像的大气传输计算

### 4.2 大气路径辐射

红外波段的大气路径辐射不可忽略：

$$L_{\text{path}}(R) = \int_0^R L_{\text{atm}}(r) \cdot \alpha_{\text{ext}}(r) \cdot \exp\left(-\int_r^R \alpha_{\text{ext}}(r') dr'\right) dr$$

$L_{\text{atm}}(r)$ 为大气层在 $r$ 处的辐射亮度，取决于大气温度和成分。

在长波红外 (LWIR, 8-12μm) 波段，路径辐射显著，目标与背景对比度降低。

### 4.3 大气折射与弯曲

在海面近地大气层中，温度梯度导致折射率垂直变化：

$$n(z) = 1 + \frac{77.6 \times 10^{-6}}{T(z)} \left(1 + 7.52 \times 10^3 \frac{e(z)}{P(z)}\right) \cdot P(z)$$

折射效应包括：
- **上/下射** (Super/Sub-refraction)：影响有效观测距离
- **海市蜃楼** (Mirage)：严重扭曲目标形状
- **ducting** (波导效应)：超常传播

**关键参考：**
- **EOSTAR** (TNO/SPAWAR, 2005)：预测海洋表面层光学湍流和折射现象 [7]
- **Kunz et al. (1996)**：基于微气象模型的湍流预测，19km 北海实验验证 [8]

---

## 5 大气湍流退化仿真

### 5.1 湍流物理基础

大气湍流由温度/密度/湿度的随机涨落引起，导致折射率空间变化。湍流强度由**折射率结构常数** $C_n^2$ 表征：

$$C_n^2(z) = 0.42 \cdot \frac{n_0^2 \cdot k \cdot D_T^2}{T_0^2} \cdot \frac{u_*^4}{\kappa^2 z^2} \cdot \frac{1}{\Phi_T(\zeta)}$$

其中：
- $n_0$ 为平均折射率
- $k$ 为 von Kármán 常数
- $u_*$ 为摩擦速度
- $\zeta = -z/L$ 为稳定度参数
- $L$ 为 Monin-Obukhov 长度

**海洋表面层典型 $C_n^2$ 值：**

| 条件 | $C_n^2$ (m$^{-2/3}$) | 湍流强度 |
|------|---------------------|----------|
| 弱湍流 (夜间) | $10^{-15} - 10^{-14}$ | 轻微退化 |
| 中等湍流 (白天) | $10^{-14} - 10^{-13}$ | 明显模糊 |
| 强湍流 (炎热天气) | $10^{-13} - 10^{-12}$ | 严重退化 |
| 极强湍流 (海面蒸汽) | $10^{-12} - 10^{-11}$ | 闪烁/扭曲 |

### 5.2 湍流对成像的影响

| 效应 | 物理描述 | 视觉表现 | 距离依赖性 |
|------|----------|----------|-----------|
| **闪烁** (Scintillation) | 强度涨落 | 亮度闪烁 | 随距离平方增长 |
| **模糊** (Blur) | 波前畸变导致点扩散函数展宽 | 图像模糊，分辨率下降 | 随距离增长 |
| **图像抖动** (Image dancing) | 波前倾斜导致像平面漂移 | 目标位置抖动 | 随距离增长 |
| **目标断裂** (Target breakup) | 强湍流下波前分裂 | 目标分裂成多个光斑 | 远距离显著 |

### 5.3 湍流仿真方法

#### 5.3.1 相位屏法 (Phase Screen Method)

**核心原理：** 将湍流大气离散为多个薄层相位屏，光波通过每个相位屏时获得随机相位扰动。

**步骤：**

1. **生成功率谱**：使用 Kolmogorov 谱或 von Kármán 谱
   $$\Phi_n(\kappa) = 0.023 C_n^2 \kappa^{-11/3}, \quad \kappa_0 \le \kappa \le \kappa_d$$
   其中 $\kappa_0 = 2\pi/L_0$ 为外尺度，$\kappa_d = (\pi/0.0617r_0)^{1/2}$ 为内尺度

2. **生成相位屏**：
   $$\phi(\xi, \eta) = k \int_{z_1}^{z_2} n(\xi, \eta, z) dz$$
   使用快速傅里叶变换（FFT）在频域生成满足功率谱的随机相位分布

3. **多屏传播**：使用角谱法或拆分步长傅里叶法在屏之间传播
   $$U_{j+1} = \text{FFT}^{-1}\left[\text{FFT}(U_j \cdot e^{i\phi_j}) \cdot T_j\right]$$
   其中 $T_j = \exp\left(i \frac{\pi \lambda \Delta z}{L^2} (f_x^2 + f_y^2)\right)$ 为自由传播传递函数

4. **强度计算**：$I = |U|^2$

**关键参考：**
- Fraunhofer 博士论文 (2022)：基于相位屏的图像级湍流仿真 [10]
- MNRAS (2015)：大口径望远镜大气相位屏仿真方法 [9]
- 海洋大气谱 SAL 成像 (Optik, 2020)：神经网络生成海洋大气相位屏 [11]
- Olivier Guyon 软件：支持多层相位屏、Cn² 廓线、风速剖面 [12]

#### 5.2.2 湍流点扩散函数法 (PSF Method)

适用于图像后处理级仿真，无需完整波前传播：

$$I_{\text{out}}(x, y) = I_{\text{in}}(x, y) \otimes h_{\text{turb}}(x, y)$$

湍流 PSF 由 Fried 参数 $r_0$ 决定：
$$r_0 = \left[0.423 k^2 \sec\theta \int_0^R C_n^2(z) dz\right]^{-3/5}$$

- $r_0$ 越大，湍流越弱
- 湍流 PSF 可用 Von Karman 模型计算

**优点：** 计算快速，适合序列生成  
**缺点：** 不模拟闪烁和目标断裂效应

#### 5.2.3 简化图像级湍流退化

对于不需要物理精度的仿真，可使用以下简化的图像处理方式：

1. **湍流模糊**：使用空间变化的模糊核（不同区域模糊程度不同）
2. **强度扰动**：叠加空间相关的高斯噪声模拟闪烁
3. **几何畸变**：局部非线性变形模拟折射

### 5.4 海洋大气湍流的特殊性

海洋表面层的湍流具有独特的垂直廓线特征：

- **近海面 ($z < 10$m)**：湍流最强，$C_n^2$ 随高度快速衰减
- **稳定层 (夜间)**：逆温层形成，近海面湍流减弱
- **不稳定层 (白天)**：强烈对流，湍流增强
- **蒸发雾层**：海面蒸发形成薄蒸汽层，导致极强的近海面湍流

海洋大气湍流建模需要**微气象输入参数**：
- 气温 $T$、湿度 $H$、风速 $u$（任一高度）
- 海表温度 $T_s$
- 风向、气压

---

## 6 海面背景生成与合成

### 6.1 海面辐射特性

#### 可见光波段

海面可见光辐射由以下分量组成：

- **镜面反射**：太阳直射光的镜面反射（耀斑）
- **天空散射光反射**：天空光的菲涅尔反射
- **水体透射**：光线进入水体后的散射与透射

海面反射率由**菲涅尔方程**和**海浪统计模型**决定：
$$\rho(\theta_i, \theta_r, \Delta\phi) = \int \int F(\theta) \cdot P(\alpha) \cdot \delta(\dots) d\alpha_x d\alpha_y$$

其中 $P(\alpha)$ 为海浪面法向分布，常用 Cox-Munk 模型：
$$P(\alpha) = \frac{1}{\pi s^2 \cos^4\alpha} \exp\left(-\frac{\tan^2\alpha}{s^2}\right)$$
$s$ 为海浪均方斜率，与风速相关。

#### 红外波段

海面红外辐射主要取决于海表温度和发射率：
$$L_{\text{sea}} = \epsilon_{\text{sea}} \cdot L_{\text{blackbody}}(T_{\text{sea}}) + \rho_{\text{sea}} \cdot L_{\text{sky}}$$

海面发射率 $\epsilon_{\text{sea}} \approx 0.97$ (LWIR)，反射率 $\rho_{\text{sea}} \approx 0.03$。

**关键参考：**
- **ShipIR/NTCS** 中的海面反射模型 (Mermelstein 1994, Shaw & Churnside 1997)
- **SEARAD** (Sea surface RADiance) 代码：偏振海面辐射和传播

### 6.2 海面波浪模型

海面波浪由以下分量叠加：

| 波浪类型 | 特征 | 建模方法 |
|----------|------|----------|
| 风浪 (Wind waves) | 频率 0.05-1 Hz，与风速相关 | JONSWAP 谱 + FFT 合成 |
| 涌浪 (Swell) | 频率 0.02-0.1 Hz，远距离传播 | 方向波谱模型 |
| 毛细波 (Capillary waves) | 高频短波，影响镜面反射 | 微斜率分布模型 |

**海浪可视化参数：**
- 波高 $H_s$ (有义波高)
- 波峰方向 $\theta_p$
- 风速 $U_{10}$ (10m 高度风速)
- 海况等级 (Beaufort scale, 0-12)

### 6.3 目标-背景合成方法

#### 方法一：物理合成（辐射级）

在辐射亮度层面进行合成：

$$L_{\text{frame}}(x, y) = L_{\text{ship}}(x, y) \cdot M(x, y) + L_{\text{sea}}(x, y) \cdot (1 - M(x, y))$$

其中 $M(x,y)$ 为目标掩膜。然后对整体帧应用大气传输和湍流效应。

#### 方法二：图像级 Copy-Paste + 调和

- **Copy-Paste**：将舰船目标嵌入海面背景图像 [6]
- **Image Harmonization**：调整目标的色调、亮度、对比度以匹配背景
  - 传统方法：自适应直方图均衡、颜色迁移
  - 深度学习方法：Transformer-based harmonization、区域自适应实例归一化
- **物理噪声模型**：添加与传感器相关的噪声以缩小合成与真实图像分布差异

#### 方法三：基于生成模型的端到端合成

- **StyleGAN2 改进版** (华北工业大学, 2024)：VAE 替代映射网络 + 自注意力机制 [12]
- **扩散模型** (Viettel, 2024)：RGB→TIR 图像到图像翻译，Schrodinger bridge 算法 [13]

---

## 7 运动速度与序列生成

### 7.1 速度对成像的影响

舰船移动速度影响以下方面：

| 效应 | 说明 |
|------|------|
| **运动模糊** | 传感器积分时间内目标移动导致模糊，模糊量 = 速度 × 积分时间 / 距离 |
| **尾迹特征** | 速度影响尾迹的强度和形态，高速时尾迹更长更明显 |
| **波浪尾迹** | 船行波（Kelvin wake），角度约 19.47°，与速度相关 |
| **姿态扰动** | 速度影响横摇/纵摇幅度 |

### 7.2 运动模糊模型

运动模糊的点扩散函数：

$$h_{\text{motion}}(x, y) = \frac{1}{L} \int_0^L \delta(x - v_x t, y - v_y t) dt$$

其中 $L$ 为模糊长度，$v_x, v_y$ 为速度在图像平面上的投影分量。

模糊长度与物理参数的关系：
$$L = \frac{v_{\text{ship}} \cdot t_{\text{int}} \cdot \cos(\alpha)}{R} \cdot f_{\text{sensor}}$$

其中：
- $v_{\text{ship}}$：舰船速度
- $t_{\text{int}}$：积分时间
- $\alpha$：速度方向与视线方向的夹角
- $R$：距离
- $f_{\text{sensor}}$：传感器焦距

### 7.3 序列生成策略

#### 参数空间设计

```
参数维度:
├── 距离: [R_min, R_max]，步长 ΔR (如 1km-20km，1km 步长)
├── 方位角: [0°, 360°]，步长 Δφ (如 0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°)
├── 俯仰角: 根据传感器高度和距离自动计算
├── 舰船速度: [0, v_max] (如 0, 5, 10, 15, 20, 25, 30 kn)
├── 海况: [Beaufort 0-6]
├── 气象条件: 晴天/多云/雾/雨
├── 湍流强度: [Cn2_weak, Cn2_med, Cn2_strong]
├── 光照条件 (可见光): 太阳高度角、方位角
└── 时间: 白天/黄昏/夜间 (红外不依赖)
```

#### 序列帧间连续性

对于视频序列，帧间应保持：

1. **目标位置连续**：根据速度矢量更新每帧的目标位置
2. **波浪连续**：使用时间相关的海浪模型，确保波面随时间演化
3. **湍流连续**：相位屏随时间更新（wind-driven phase screen advection）
4. **光照连续**：太阳角度随时间变化

#### 湍流时序仿真

湍流相位屏的时变模型：

$$\phi_j(\xi, \eta, t + \Delta t) = \phi_j(\xi - v_w \Delta t, \eta, t) + \delta\phi_j(\xi, \eta, t)$$

其中：
- $v_w$ 为风速（相位屏平流速度）
- $\delta\phi_j$ 为随机增量，满足 Kolmogorov 时空谱

---

## 8 传感器退化模型

### 8.1 传感器 MTF（调制传递函数）

总 MTF 为各分量的乘积：

$$MTF_{\text{total}}(f) = MTF_{\text{optics}}(f) \cdot MTF_{\text{detector}}(f) \cdot MTF_{\text{smear}}(f) \cdot MTF_{\text{processing}}(f)$$

| 分量 | 模型 | 参数 |
|------|------|------|
| 光学 MTF | 衍射极限 + 像差 | 焦距、光圈、像差系数 |
| 探测器 MTF | 像素积分效应 | 像素尺寸、填充因子 |
| 拖曳 MTF | 电子拖曳 | 拖曳效率 |
| 处理 MTF | 信号处理链 | 滤波器参数 |

### 8.2 噪声模型

$$N_{\text{total}}^2 = N_{\text{shot}}^2 + N_{\text{read}}^2 + N_{\text{dark}}^2 + N_{\text{quantization}}^2 + N_{\text{fixed_pattern}}^2$$

| 噪声类型 | 公式 | 说明 |
|----------|------|------|
| 散粒噪声 | $\sqrt{S \cdot \eta}$ | 光子统计噪声 |
| 读出噪声 | 常数 | 电子学噪声 |
| 暗电流噪声 | $\sqrt{I_d \cdot t_{\text{int}}}$ | 热激发载流子 |
| 量化噪声 | $\Delta/ \sqrt{12}$ | ADC 量化误差 |
| 固定图案噪声 | 空间相关 | 像素响应非均匀性 |

---

## 9 开源数据集与工具

### 9.1 数据集

| 数据集 | 模态 | 规模 | 来源 | URL |
|--------|------|------|------|-----|
| ISDD | 红外 | 公开数据集 | 开源 | https://github.com/yaqihan-9898/ISDD |
| NSLSR | SWIR+LWIR | 1,205 对 | 浙江大学 | github.com/Yanyin-Guo/LSFDNet |
| VAIS | 热/可见光配对 | 舰船码头图像 | 公开 | - |
| 睿创微纳 | 红外 | 海岸防御场景 | 商业 | raytrontek.com |

### 9.2 仿真工具

| 工具 | 类型 | 适用性 | 获取方式 |
|------|------|--------|----------|
| **ShipIR/NTCS** | 舰船 IR 特征仿真 | 红外全链路 | 商业 (W.R. Davis) |
| **MODTRAN** | 大气辐射传输 | 大气透过率/路径辐射 | 免费 (AFRL) |
| **EOSTAR** | 海洋大气光学仿真 | 湍流/折射 | 免费 (TNO) |
| **Guyon 湍流软件** | 相位屏生成 | 湍流波前序列 | 开源 (Subaru) |
| **Blender** | 3D 渲染 | 可见光渲染 | 开源 |
| **PyTorch3D** | 可微渲染 | 梯度优化的视角合成 | 开源 (Meta) |

### 9.3 深度学习合成方法

| 方法 | 模态 | 特点 |
|------|------|------|
| StyleGAN2+VAE | 红外舰船图像生成 | 解决数据稀缺问题 |
| 扩散 I2I (Schrodinger bridge) | RGB→TIR | 跨模态翻译 |
| RS-ISP | 遥感合成 | 物理噪声建模 + 调和 |

---

## 10 推荐实施方案

### 10.1 方案 A：物理驱动仿真（高精度）

```
适用场景: 系统性能评估、探测距离分析、军事仿真
```

**Pipeline：**

1. **目标建模**：ShipIR/NTCS 或自建 3D 热传导模型
2. **大气传输**：MODTRAN 计算透过率和路径辐射
3. **湍流退化**：相位屏法（多屏传播），Cn² 使用微气象模型计算
4. **海面背景**：Cox-Munk 海面模型 + 海温辐射
5. **传感器退化**：MTF + 噪声模型
6. **序列生成**：参数化驱动，帧间连续更新

**优点：** 物理可解释、参数可调控、可评估极限性能  
**缺点：** 需要详细目标几何和材料参数、计算成本高

### 10.2 方案 B：混合仿真（效率优先）

```
适用场景: 检测算法训练数据增强、快速原型验证
```

**Pipeline：**

1. **目标提取**：从模型图片中分割目标
2. **大气退化**：使用湍流 PSF 卷积 + 距离相关的对比度衰减
3. **海面合成**：Copy-Paste + Image Harmonization
4. **传感器退化**：添加 MTF 模糊 + 高斯噪声
5. **序列生成**：随机参数采样

**优点：** 快速、易于实现、适合大规模数据生成  
**缺点：** 物理精度低、难以评估真实系统性能

### 10.3 方案 C：深度学习驱动

```
适用场景: 跨模态合成、复杂退化模拟
```

**Pipeline：**

1. **训练生成模型**：StyleGAN2 / 扩散模型，学习真实舰船图像分布
2. **条件控制**：输入距离、角度、湍流强度等条件向量
3. **跨模态翻译**：RGB 模型图片 → 红外仿真图像
4. **域适应**：确保仿真图像与真实数据分布一致

**优点：** 可模拟复杂退化、生成逼真图像  
**缺点：** 需要大量训练数据、难以精确控制参数

### 10.4 推荐组合

**最佳实践：方案 A + B 组合**

- 使用方案 A 生成小批量高精度仿真数据作为"金标准"
- 使用方案 B 大规模生成训练数据
- 使用生成模型（方案 C）补充方案 B 中难以模拟的复杂退化

---

## 11 关键参考文献

1. Zhou, S. et al. "High-Precision Multi-View Simulation of Ship Infrared Characteristics Using BP-ERMCM." *Applied Sciences*, 2026, 16(5), 2318. DOI: 10.3390/app16052318
2. W.R. Davis. "ShipIR/NTCS: Design and Analysis for IR Signature Management." https://wrdavis.com/ntcs.html
3. Vaitekunas, D.A. "IR Susceptibility of Naval Ships Using ShipIR/NTCS." *SPIE Defence, Security, and Sensing*, 2010, Paper 7662-31.
4. Vaitekunas, D.A. et al. "Improved Signature Prediction Through Coupling of ShipIR and CFD." *SPIE*, 2011, Paper 8014-24.
5. Jin et al. "Infrared Ship Signature Prediction Using Measured BRDF Data." GWU, 2004.
6. "Physics Guided Remote Sensing Image Synthesis Network for Ship Detection." *IEEE TGRS*, 2023.
7. Kunz, G.J. et al. "Effects of Atmospheric Refraction and Turbulence on Long-Range IR Imaging in the Marine Surface Layer." *SPIE*, 2005. DOI: 10.1117/12.614884
8. Kunz, G.J. et al. "Validation of a Bulk Turbulence Model with Thermal Images." *SPIE Vol. 2828*, 1996.
9. "Simulation of Atmospheric Turbulence Phase Screen for Large Aperture Telescopes." *MNRAS*, 2015, 447, 3467.
10. "Imaging Simulation of Atmospheric Turbulence Based on Phase Screens." Fraunhofer Institute, 2022.
11. Lu, T. et al. "Neural Network Based Synthetic Aperture Ladar Imaging Through Marine Atmosphere." *Optik*, 2020, Vol. 219.
12. Zhang, Y. et al. "A Ship Detection Method in Infrared Remote Sensing Images Based on Image Generation and Causal Inference." *Electronics*, 2024, 13(7), 1293.
13. Vo, D.T. et al. "An Approach to Synthesize Thermal Infrared Ship Images." *OpenReview*, 2024.
14. "A Comprehensive Survey on Synthetic Infrared Image Synthesis." arXiv:2408.06868v2, 2024.
15. Yildirim, M. "Modeling Second Generation FLIR Sensor Detection Recognition and Identification Range with Polarization Filtering." Naval Postgraduate School, 2000.
16. Olivier Guyon. "Atmospheric Turbulence Software." Subaru Telescope. https://subarutelescope.org/staff/guyon/06software.web/30AtmosphericTurbulence.web/content_nomenu.html

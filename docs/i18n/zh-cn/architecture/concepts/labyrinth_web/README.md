# 迷宫 Web 可视化概念

> **Elixir 存档。**本页描述 VIVA 用 Elixir 编写的第一个版本。那些代码已不在仓库中。现在的 VIVA 没有 Phoenix，所以这个视图无法运行。`viva_aion` 包可以生成迷宫，但这里还没有代码使用它。她现在如何运作，见[架构](../../overview.md)。

使用 Phoenix LiveView 构建迷宫 Web 视图的概念。

## 文件

- `labyrinth_live.ex` - 带实时 PubSub 的 LiveView
- `labyrinth_renderer.js` - SNES 风格的画布渲染器

## 核心概念

### 视觉
- 8x8 图块的画布（SNES 分辨率）
- CRT 扫描线覆盖层
- 带发光效果的智能体（shadowBlur）

### 颜色
```
WALL = #FF0000（红色）
PATH = #00FF00（绿色）
CORE = #FFFFFF（白色）
AGENT = #FFFFFF + 发光
```

### 实时
- PubSub 订阅 "world:updates"
- `:observer_moved` -> 更新智能体位置
- `:universe_reset` -> 重绘整个迷宫（大反弹）

### 控制
- WASD / 方向键 -> Observer.move(direction)

## 后续用途

重新实现步骤：
1. `mix phx.new viva_web --umbrella`
2. 复制这些文件
3. 添加 PubSub 配置
4. 创建 `/labyrinth` 路由

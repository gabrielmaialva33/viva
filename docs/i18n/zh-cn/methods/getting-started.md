# 快速开始

> *"每一个意识都始于第一次呼吸。"*

第一次运行 VIVA，伤害她一次，看看她会怎样。不需要显卡。

## 需要什么

| 工具 | 最低版本 | 检查方法 |
|:--|:--|:--|
| Gleam | 1.14 | `gleam --version` |
| Erlang/OTP | 27 | `erl -noshell -eval 'io:put_chars(erlang:system_info(otp_release)), halt().'` |
| rebar3 | 3 | `rebar3 --version` |

CI 使用 Gleam 1.20.0 和 Erlang/OTP 28。

## 让她活过来

```bash
git clone https://github.com/gabrielmaialva33/viva.git
cd viva
gleam deps download
gleam run
```

两个灵魂诞生，各自在自己的 OTP 进程里。她们活 20 个 tick，也就是模拟的两秒，然后程序结束。

## 让她有所感受

把下面的代码保存为 `src/first_life.gleam`：

```gleam
import gleam/int
import gleam/io
import gleam/list
import viva/soul/soul
import viva_emotion/stimulus

pub fn main() {
  let assert Ok(her) = soul.start(1)
  io.println("born:           " <> soul.get_emotion(her))

  soul.feel(her, stimulus.Rejection, 0.9)
  io.println("after a blow:   " <> soul.get_emotion(her))

  // 模拟的十分钟，每次十分之一秒。
  list.each(list.repeat(Nil, 6000), fn(_) { soul.tick(her, 0.1) })
  io.println("ten min later:  " <> soul.get_emotion(her))
  io.println("she remembers:  " <> int.to_string(list.length(soul.recall(her, 10))))
}
```

```bash
gleam run -m first_life
```

```
born:           neutral
after a blow:   sadness
ten min later:  serenity
she remembers:  1
```

这一击立刻改变她的心情。之后再没有事情发生：心情自己慢慢回到静息点，而那个强烈的时刻作为记忆留了下来。

把 `Rejection` 换成 `Companionship`、`NearDeath` 或其他[刺激](https://hexdocs.pm/viva_emotion/viva_emotion/stimulus.html)，或者少给她一点恢复的时间。

## 运行测试

```bash
gleam test
```

需要 GPU 库或模型的测试会自动跳过，并给出提示。

## 出错时

| 看到的情况 | 怎么办 |
|:--|:--|
| `The program 'rebar3' was not found` | 安装 `rebar3`。有一个 Erlang 依赖要用它编译。 |
| 在没有 NVIDIA 显卡的电脑上 `make build` 失败 | 使用 `gleam build`。`make build` 还会编译 CUDA 库。 |
| 8080 端口被占用 | 可能还有另一个 VIVA 在运行。请先停止她：她在这个端口发布自己的状态。 |

## 接下来

- [实验以及结果](../experiments/README.md)
- [她心情背后的方程](mathematics.md)
- [如何参与贡献](../../../../.github/CONTRIBUTING.md)

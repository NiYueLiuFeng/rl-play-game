# rl-play-game

目标是让 AI 根据手机画面操作《王者荣耀》。首期采用 1v1 和 NVIDIA GPU 训练，分为两条路线。

- [官方环境](src/official/) 复用腾讯 HoK1v1 SDK、LSTM 和 PPO 损失。通过独立 Python 3.9 进程连接 Gamecore。
- [视觉环境](src/vision/) 通过 Android SDK Platform-Tools 截屏和触控，先用标注画面做行为克隆，在电脑推理并控制手机。

运行命令和验证范围见 [1v1 开发指南](doc/1v1.md)。真实 Gamecore 对局、手机实测和端侧部署尚未完成。两条路线的输入、动作空间和模型权重不同。

## 本地教学环境快速开始

在仓库根目录使用 Python 3.10 或更高版本运行。无需安装第三方依赖。

```bash
# 先测随机策略，再训练并加载模型评估
python3 -m rl_play_game random
python3 -m rl_play_game train --episodes 3000 --seed 42
python3 -m rl_play_game eval --episodes 100 --seed 100000
python3 -m unittest discover -v
```

训练默认覆盖 `runs/q_table.json`。保留多个实验时，给训练和评估命令传入相同的 `--model runs/experiment-1.json`。随机策略和模型评估默认都从种子 100000 开始，每局递增 1，便于对照。评估输出胜负局数、超时局数、胜率和平均每局累计奖励。超时计入胜率分母。

## 本地实验的范围

- [环境](rl_play_game/env.py) 只观察双方生命值、距离和敌方攻击预警。开局双方各有 3 点生命，距离为 1 至 3，预警有开和关两种状态。
- 每步可前进、后退、攻击或等待。距离为 1 时攻击造成 1 点伤害。对手交替靠近和出击，预警开启时会在我方行动后对距离为 1 的目标造成 2 点伤害。击杀可打断出击。
- 获胜奖励为 +1，失败为 −1，其他步为 −0.01。每局最多 24 步。
- [智能体](rl_play_game/agent.py) 使用学习率 0.2、折扣因子 0.95，探索率从 1 线性降至 0.05。评估时选择价值最高的动作，并列时随机选择。

只有 6 种初始状态，对手固定。不同种子的评估会重复这些状态，胜率仅用于检查算法和环境能否配合运行。

下一步见[对战环境接入说明](doc/environment.md)。

## 按需下载 Wine 9.0 安装包

仅在 Linux 上用 [Gamecore Dockerfile](src/official/hok_env/dockerfile/dockerfile.gamecore) 构建含 Wine 的镜像时需要这四个包（约 190 MiB）。手机视觉采集、GPU 模型训练和连接已有 Gamecore 服务均可跳过。Gamecore 服务端和许可证需[单独申请](https://tencentarena.com/aiarena/en/open-gamecore)。

安装包来自[腾讯 hok_env 固定版本](https://github.com/tencent-ailab/hok_env/tree/c6e0029a5e4b6e037a049804fdbe23ac74484311/3rd/wine_debs)。在仓库根目录运行以下 Bash 命令，按[校验清单](src/official/wine.sha256)下载并核对 SHA-256。已通过校验的文件会跳过。

```bash
(
  set -eu
  base=https://raw.githubusercontent.com/tencent-ailab/hok_env/c6e0029a5e4b6e037a049804fdbe23ac74484311/3rd/wine_debs
  manifest="$PWD/src/official/wine.sha256"
  dir=src/official/hok_env/3rd/wine_debs
  mkdir -p "$dir"
  cd "$dir"
  while read -r hash file; do
    if printf '%s  %s\n' "$hash" "$file" | sha256sum -c --status -; then
      continue
    fi
    curl -fL --retry 3 "$base/$file" -o "$file.part"
    printf '%s  %s\n' "$hash" "$file.part" | sha256sum -c -
    mv "$file.part" "$file"
  done < "$manifest"
  sha256sum -c "$manifest"
)
```

下载目录已加入 `.gitignore`，无需提交安装包。

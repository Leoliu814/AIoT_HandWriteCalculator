# PaperMind · 手写算式计算器

**用 M5Stack UnitV2 拍下普通纸上的算式，实时计算或批改答案。** 一次可识别 1～6 道横式，无需方框、印刷模板或完整纸边。在电脑上也可以用手写板、导入照片和内置样图体验。

[下载 PaperMind 2.3 完整包](https://github.com/Leoliu814/AIoT_HandWriteCalculator/raw/refs/heads/main/dist/PaperMind-v2.3.zip) · [运行依赖](requirements.txt) · [测试报告](docs/TESTS.md) · [MIT 许可证](LICENSE)

![PaperMind 同屏识别四题。第一题 23×19 得 437，第四题 7+9=17 被标为需要订正。](docs/multi.png)

## 快速开始

已在 Windows 64 位和 Python 3.12 上测试。项目自带三个识别模型，日常使用无需训练、GPU 或云端 API。安装依赖后，内置示例可离线运行。

### 1. 获取项目

下载上方 ZIP 并进入解压后的 `PaperMind` 目录，或用 Git 克隆仓库。

```powershell
git clone https://github.com/Leoliu814/AIoT_HandWriteCalculator.git
cd AIoT_HandWriteCalculator
```

### 2. 安装并启动

在含有 `app.py` 的目录打开 PowerShell，执行以下命令。直接使用虚拟环境的 Python 即可，无需修改脚本执行策略。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --open
```

浏览器会打开 [本机计算器](http://127.0.0.1:8765/)。保持终端运行，结束时先停止预览，再按 `Ctrl+C`。下次可以直接双击 `Start_PaperMind.cmd`。若 8765 已被其他程序占用，可用 `app.py --port 8766 --open` 指定其他端口。

### 3. 先试一张图

打开 **导入照片 → 多题示例**。点击画面里的编号或结果列表即可切题。可以把第 4 题修正为 `7+9=16`，检查批改结果是否变成“正确”。这个步骤不需要相机。

| 示例输入 | 页面表现 |
| --- | --- |
| `23×19` | 显示 **437** |
| `128+36×2` | 先乘后加，显示 **200** |
| `72÷8=9` | 判断为正确 |
| `7+9=17` | 提示订正并显示正解 **16** |
| `1÷3` | 显示精确分数及近似值 |
| `12÷0` | 提示除数不能为零 |

## 连接 UnitV2

1. 用支持数据传输的 USB Type-C 线连接 UnitV2 和电脑。等待设备启动。若系统没有识别 USB 网卡，请参考 [M5Stack 官方连接说明](https://docs.m5stack.com/zh_CN/compute/unitv2/base_functions) 安装对应驱动。
2. 确认连接的是自己的设备，电脑应获得 `10.254.239.x` 地址。第一次使用时，在项目目录的另一个 PowerShell 窗口执行下列命令。核对设备指纹后输入 `YES`。第二条命令用合成图检查板端识别，无需打开镜头。

```powershell
.\.venv\Scripts\python.exe tools\pair.py
.\.venv\Scripts\python.exe tools\check_board.py --angles --problems
```

3. 在网页中点 **UnitV2 相机 → 开启相机**。用深色笔横写一行 `12−7`，移开手，待显示 5 后给减号添一竖，结果应更新为 19。写上 `=19` 可以继续演示自动批改。
4. 多题可以分行，或在同一行留出约两个普通数字高度的空白。点击某道题会定格预览。「修正」「计算」「批改」只对当前题生效。点「继续预览」可以换题，结束时点「停止预览」。

**连接和数据处理**　电脑通过 SSH 连接 `10.254.239.1`，校验已配对的主机密钥，然后同步必需文件到板上的 `/home/m5stack/papermind`。首次配对信息只保存在 `local/known_hosts`。改过设备出厂密码时，请在启动服务和运行自检的进程中设置 `PAPERMIND_DEVICE_PASSWORD`。请勿将密码、密钥或配对文件提交到仓库。

## 工作原理

| 输入方式 | 识别与计算位置 |
| --- | --- |
| UnitV2 相机 | 板端采集画面、识别笔迹、计算和批改。电脑提供网页、显示结果并处理手动修正 |
| 手写板 | 默认由电脑识别。勾选「用 UnitV2 识别手写」可将笔迹图发给设备识别 |
| 导入照片 | 电脑处理 JPG 或 PNG，支持选择文件、拖放和粘贴 |

相机预览与识别独立运行。程序用局部对比度提取笔迹，再按方向、位置与间距分题，对每题分别校正倾斜。整行卷积网络通过 CTC 解码输出字符序列，单字模型复核容易混淆的笔画，例如 7、长尾 9 和窄乘号。计算器用整数和分数运算处理优先级，最后才比较等号右侧的答案。

- **实时读数**　每道题分别核对连续两次读数。画面里的相同题目也按位置分别保留。按「定格」会读取当前显示帧。
- **试算与修正**　算式合法但字迹存疑时先给出试算结果，橙色字符提示需要核对。点「修正」可编辑原文并重算。
- **历史记录**　自动预览不写入历史。点击「计算」或「批改」后，浏览器本地最多保留 60 条文字记录。试算记录不计入已确认错题。应用不会自动保存相机画面和导入照片。
- **支持范围**　支持多位整数、开头的负号、四则混算和整数答案批改。算式最多 18 个字符，等号右边含负号最多 12 个字符。暂不支持括号、小数输入、竖式或一道题跨行书写。

本版网页运行在电脑的 `127.0.0.1`。使用 UnitV2 实时演示时需要保持电脑端服务运行。当前发布包不包含板端独立网页、蓝牙通信或语音播报。

## 验证结果

| 测试 | PaperMind 2.3 结果 |
| --- | --- |
| 单元测试 | 48 项通过 |
| 合成正面单题图 | 2,878 / 3,000 张原文完全正确。2.2 已读对的 2,877 张全部保留 |
| 合成多题图 | 400 页的题数均正确，379 页的每道题都读对且有结果 |
| 真实 UnitV2 处理合成图 | 27 个旋转用例、22 个长尾数字与布局用例全部通过 |
| 板端单次处理示例 | 四题 329 ms，六题 349 ms，未计取帧、传输和浏览器显示时间 |

这些数据来自指定样本和测试条件。现场的笔迹、反光、失焦、间距和透视变化会影响结果。详见 [完整测试方法与局限](docs/TESTS.md)、[板端验收记录](docs/board.json) 和 [多题统计](docs/multi-benchmark.json)。

## 测试、训练和打包

离线单元测试只需要 [运行依赖](requirements.txt)。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

浏览器交互测试另需 [Playwright](requirements-test.txt)。已有可用 Chrome 或 Edge 时，可以跳过 Chromium 下载命令。下面两项测试默认使用临时本地服务和模拟相机传输。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe tests\browser_smoke.py
.\.venv\Scripts\python.exe tests\browser_problems.py
```

<details>
<summary>可选操作 · 重新训练模型</summary>

训练使用 PyTorch、MNIST 数字和程序生成的算式笔画。首次运行会下载并校验数据，缓存放在 `local/`。训练会覆盖对应权重及训练记录，请在独立项目副本中运行。模型参数和训练配置分别保存在 `models/*.npz` 和 `models/*.json`。

```powershell
py -3.12 -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv-train\Scripts\python.exe train\train.py
.\.venv-train\Scripts\python.exe train\lines.py
.\.venv-train\Scripts\python.exe train\verify_digits.py
```

</details>

执行 `.\.venv\Scripts\python.exe tools\package.py` 会在 `output/` 下生成 `PaperMind-v2.3.zip`。打包脚本逐项校验文件，排除本机配对、虚拟环境、训练缓存和旧版压缩包。仓库提供的下载包可用 [SHA-256 校验值](https://github.com/Leoliu814/AIoT_HandWriteCalculator/blob/main/dist/SHA256SUMS) 核对。

## 代码导航

| 文件或目录 | 用途 |
| --- | --- |
| [app.py](app.py)、[web/](web/) | 本地 HTTP 服务、预览、输入、结果展示与记录 |
| [device.py](device.py)、[edge.py](edge.py) | 设备配对校验、程序同步与板端指令 |
| [unit_camera.py](unit_camera.py)、[live.py](live.py) | MJPEG 取帧、异步识别、定格帧匹配 |
| [papermind/free.py](papermind/free.py)、[groups.py](papermind/groups.py) | 提取笔迹、倾斜校正、多题拆分与排序 |
| [papermind/sequence.py](papermind/sequence.py)、[recheck.py](papermind/recheck.py) | 整行解码及单字复核 |
| [papermind/arithmetic.py](papermind/arithmetic.py) | 输入检查、精确计算与批改 |
| [models/](models/)、[train/](train/) | 已训练的权重、训练参数与训练脚本 |
| [tools/](tools/)、[tests/](tests/)、[docs/](docs/) | 设备自检、样例生成、回归测试与报告 |

## 常见问题

- **找不到设备**　先检查数据线和 USB 网卡，再确认 `10.254.239.x` 地址及配对状态。网页右上角的直连标记只反映路由和配对文件，板端自检能验证实际通信。
- **相机被占用**　关闭原厂预览、其他相机页面或正在使用镜头的 Notebook，再点「开启相机」。切到其他浏览器标签后相机会自动停止。
- **两题被连读**　优先分行，确保上下行笔画没有相连。并排书写时加大两题之间的空白。斜拍时给算式两端留出边距，避免裁掉首尾数字。
- **缺少依赖**　请确认安装依赖和启动程序用的是同一个 `.venv\Scripts\python.exe`。重新下载或解压项目后需要重新创建虚拟环境，使用设备时还需重新配对。

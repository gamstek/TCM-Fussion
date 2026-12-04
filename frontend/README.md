# frontend｜中药显微鉴别前端（Chainlit）

## 用途

用户上传一张或多张显微图，前端调用后端 `multi-view` 入口创建独立 case，并在页面
按时间线展示：A 三模型候选提名、规划思考文本、工具执行步骤、推理中间图片
（YOLO 裁图、分割掩码/叠加图、测量结果叠加图）和最终判别报告。支持运行中取消、
多会话；左侧历史会话栏可打开已完成或进行中的会话。

前端**只读**后端产物，不修改推理逻辑、计分规则、证据版本与候选审查机制。

## 数据来源

只读 `运行结果/<case>/` 与 `runs/fusion_<id>/` 下的：

| 文件 | 用途 |
| --- | --- |
| `interface_status.json` | 任务状态、阶段、视野数与错误码 |
| `a_prediction.json` | 每视野候选榜，前端按标签跨视野等权平均 |
| `agent_trace.json` | `phase=thought` 的隐藏思考 `reasoning_content`、决策说明、所选动作、停止原因、证据版本 |
| `planning_stream.jsonl` | 规划请求的 SSE 增量（`start`/`reasoning`/`content`/`done`/`error`），供运行中实时展示 |
| `workflow/operations.json` + `workflow/action_timeline.json` | 工具执行终态与耗时 |
| `workflow/ops/<op>/…` | 检测裁图、补扫裁图、分割掩码/叠加图、分类判别、观察文本、测量结果叠加图与数值 |
| `output.json` / `final_assessment.json` / `report.md` | 交付状态、候选对比、复核原因与报告正文 |

上传阶段由前端写出与后端入口一致的 `input_proof.json`（`views` 顺序 + SHA256），
后端会再次校验路径、哈希与重复性。TIFF 输入会额外生成 PNG 预览用于界面展示，
后端仍使用原始 TIFF。

会话记录保存在 `frontend_runtime/sessions/<会话 ID>.json`：包含上传图像清单、
样品代号、关键对话事件、会话状态和关联的 case 根目录。新建对话不会删除旧记录；
左侧“历史会话”从 `public/sessions.json` 读取会话清单，点击后整页打开对应会话。
进行中的会话由后台看护任务持续更新，切换页面不会中断后端运行；没有会话记录的
旧 case 会在首次使用时导入为历史会话。左侧会话条目的“⋯”菜单支持重命名和删除：
重命名只修改显示标题（写入 `title_locked`，不再被后续自动标题覆盖）；删除只移除
会话记录，保留 `运行结果/<case>`，并把会话 ID 与 case 根写入
`frontend_runtime/sessions/_deleted.json` 墓碑，防止后台看护写回或旧 case 再次导入。
删除当前打开的会话会清除 `tcm_session` cookie 并回到上传页。

界面中的工具产物、输入裁图和会话图像通过 `/thumb` 读取缩略图（最长边 960 px 的
JPEG，缓存在 `frontend_runtime/thumbs`）；`public/custom.js` 对缩略图做懒加载，
进入视口并停留约 180 ms 后才请求。缩略图只用于界面展示，不修改 `运行结果/<case>`
中的原图。

当前打开的会话从“运行中”变为完成/失败/取消时，侧栏轮询会触发一次整页刷新；
历史回放结束时还会显示“会话状态：<状态>”作为完成标记，若已结束的会话在页面稳定后
仍缺少该标记，侧栏也会自动重放一次，避免聊天区因页面挂起或连接中断而停在旧步骤。
聊天区离开底部时右下角出现“回到底部”按钮，点击恢复跟随；点击展开/收起步骤不再
停止自动跟随。

## 运行

在本目录（项目根）下执行：

```bash
# 1) 安装前端依赖（与后端共用同一解释器环境；pip 镜像按本机配置）
python -m pip install -r frontend/requirements-frontend.txt

# 2) 启动
chainlit run frontend/app.py -w
```

本工作区（Linux）已建立三套环境，可直接使用脚本启动：

```bash
./frontend/start.sh          # 默认 8000 端口
./frontend/start.sh 8123     # 指定端口
```

脚本固定使用 `.venv/bin/python`（Python 3.12），默认 `--headless`，并把 `TCM_A_PYTHON`
预置为 `.venv/vision/bin/python`；其余参数原样传给 `chainlit run`（如 `--watch`）。

也可手工启动：

```bash
.venv/bin/python -m chainlit run frontend/app.py
```

设置面板中的 A 解释器默认自动检测（`TCM_A_PYTHON` → `.venv/vision/bin/python` →
`.venv/vision/Scripts/python.exe`），通常无需填写；如检测失败或需临时覆盖，再在面板中指定。

启动后：

1. A 解释器默认自动检测 `.venv/vision`，可在设置面板覆盖；后端解释器、输出根与超时也在设置面板；
2. 进入会话即显示上传卡片，上传图片并填写样品代号（测试目的默认“显微鉴别”）；
3. 实跑入口先创建 case 并执行环境检查，未通过时不进入模型推理；通过后轮询渲染；
4. 运行中可点击输入框右侧的停止按钮，前端有界终止子进程进程树；
5. 左侧“历史会话”列出已完成与进行中的会话，点击即可在主界面查看；进行中的会话会持续同步。

页面标题等界面配置位于项目根 `.chainlit/config.toml`（Chainlit 以工作目录为应用根）。
`chainlit.md` 与 `.chainlit/translations/zh-CN.json` 为项目自定义的说明页和中文提示，
纳入版本管理；其余 Chainlit 运行时缓存不提交。

## 边界

- 不伪造终止状态：取消只终止前端持有的子进程，case 的终态由后端记录。
- 不自动重试计费请求：子进程失败只展示退出码与日志尾部。
- 分数口径与后端一致：`rule_score` 是正式证据分，`fused_score` 是 A/B 加权融合分，
  均不是校准正确率；界面保留复核标记与原报告正文。
- 会话页是只读查看；切换页面或关闭浏览器不会中断已登记的后端运行，可在会话页点击“停止此会话的运行”。
- 历史会话关联的 case 绝对路径可能来自其他机器，前端只按 case 根相对定位产物。

## 模块分工

| 文件 | 职责 |
| --- | --- |
| `app.py` | Chainlit 入口：上传、设置、实跑（含环境检查）、轮询、会话查看、取消、规划思考实时增量展示、缩略图路由 |
| `artifacts.py` | 只读解析 case 产物（含规划思考隐藏思考、原始说明与流式增量）；半写 JSON 容忍 |
| `sessions.py` | 文件式会话记录：事件、上传清单、运行关联、侧栏清单、旧 case 导入、重命名与删除墓碑 |
| `public/custom.js` | 左侧历史会话栏（含重命名/删除菜单与对话框）、右侧运行导航、会话选择 cookie、会话查看页自动滚动、图片懒加载 |
| `public/sidebar.css` | 侧栏与运行导航样式、状态样式与主区域偏移 |
| `inputs.py` | 图像校验、短标签校验、`input_proof.json` 清单生成 |
| `runner.py` | 后端 `multi-view` 子进程、输出收集、有界终止 |
| `presentation.py` | 无框架依赖的 Markdown 渲染（报告、工具结果、规划思考隐藏思考/原始说明；可单测） |

# 智能家居基模 1.0 开发版

目标是在本地把一句话翻译成可核查的完整计划。当前沿用易来 Pro LAN 现有发现能力和 Qwen3.5-9B，训练 LoRA 和决策头。协议适配器与模型之间只交换一个房间的能力目录和结构化建议。还未接入 Matter。

## 一条请求怎样处理

1. 从已验证的拓扑和发现清单构造 `Room`，或从一次可信的单房间快照构造测试目录。场景名必须由本地登记提供。房间不全、重名、产品类型或通道不认识时拒绝导入。快照本身无法证明房间完整性。
2. `questions` 保留用户原话，按登记名定位对象，按明确单位提取候选值。程序不按动词决定开关。首批将整句意图和各对象的动作问题一起提交给 9B，启用整句复核时再在同一批附加一道题。通用离线包仅对下文所述的延时冲突追加一批评分。批次数不能直接换算为底层模型的计算次数。
3. `resolve` 检查读取和写入是否矛盾、动作个数是否一致、哪些设备需要保持。并列动作缺一项时整体停止。评分相同的最高选项视为未决。明确交由老师处理时只返回 `mentor`，当前工具不调用外部服务。
4. `advise_profile` 在本地读取已登记房间，`advise` 对已经完成的建议检查目标。原话明确点到其他已登记房间时停止。触点写入需要能在原话中找到唯一的面板或继电器和明确的通道号，而且与模型选择相符。冲突时整份建议清空，`abstained` 给出原因。程序不能另选一个动作。缺少其他房间的登记名时，检查无法识别相应地点。多触点组合目前会停下。
5. 输出 `home.plan.v1`。其中 `steps` 列出目标，`preserve` 单列要保持原状的设备，`request_binding` 只绑定用户原话、当前房间目录和评分题目，不包含其他房间的名单。全部回放均为 `executed=false`。摘要用于复核一致性，不能证明用户身份或批准操作。

| 本地目录 | 可提议的目标 |
| --- | --- |
| 灯 | 开关、1 至 100% 亮度、2700 至 6500 K 色温 |
| 窗帘 | 全开、全合、停止、0 至 100% 位置 |
| 面板、继电器 | 已登记的触点闭合或断开、自身背光、状态 |
| 传感器 | 只读状态、照度和运动 |
| 已登记场景 | 单独执行某个场景 |
| 房间 | 设备清单、所有灯全开或全关 |

当前只支持明确点名一至两个对象，或简单整屋目标。只认已登记名字，不能保证能理解别名、中文数词、代词、省略、其他房间和未登记对象。没有点名时仍可能把一个未知对象误解为全屋操作。一个对象目前只有一个动作，不能完整表达先开灯再调光、同灯多属性、跨时间步骤或场景展开。保持要求也需要模型正确识别。不得把建议直接接到网关。

## 延时如何复核

通用离线包的 `load` 和 `replay` 在已有复核之后检查时间约束。当原计划建议立即操作，而原话带有能识别的明确时长时，不保留立即操作。若用户点名两盏灯，计划只开关一盏、保持另一盏，且只有一个时长，使用同一 9B 再并行回答两个问题。只有同时判断为需要转交和单次等待，才输出不含设备动作的 `mentor`。其他情况停止。查询、已有的停止或转交结果、普通即时开关都不增加这次评分。额外评分用时计入 `inference_ms`。

这项检查只覆盖带数量和时间单位的表达，不能保证理解所有绝对时刻、省略、复合条件或上下文。它不签发定时任务，也不向外部模型发送内容。旧离线包的代码摘要不同，需要用对应代码复现，或重新打包后单独验收候选版。

## 用完整房间包批量验收

已有封装好的 `home.offline.room-kit.v1` 时，可以直接用下列两条命令。封装过程见[整间房的计划生成与复核](#把整间房的计划生成与复核打成同一份离线包)。这份包在通用包上增加了数值、动作和撤回等复核，两个入口的包和摘要不能互换。

在隔离环境使用与发布版本对应的可信代码。`NF4` 指向本地基座，`ROOM_BUNDLE` 是含 `room.json` 和 `request/` 的私有目录，`ROOM_PIN` 和 `INPUT_SHA` 分别来自独立保存的发布记录和测试集清单。先核验包，再在同一进程里加载一次模型并按序处理整批请求。

```bash
export PYTHONPATH=src
python -B scripts/home_base_room_cli.py verify \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --digest "$ROOM_PIN"
python -B scripts/home_base_room_cli.py replay \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --digest "$ROOM_PIN" \
  --input "$RECORDS" --input-sha256 "$INPUT_SHA" --output "$RESULT"
```

- 输入为私有 JSONL。每行只含 `room`、`registered_rooms`、`snapshot`、`text` 和可选的 `registered_scenes`。标准答案另存。输入上限为 4,096 行、每行 256 KiB、总计 16 MiB。所有行在加载 9B 之前校验。
- 输入和结果保存在仓库、基座和包目录外。输出使用一个新文件，父目录须已存在且支持硬链接。程序只在全部回执通过校验后发布结果，不覆盖已有文件。每行对应一条原请求，可交给 `home_base_release_audit.py` 比较。回执含设备名称，只保存在本机私有目录。
- 汇总给出两个文件的摘要、各类计划数、追加评分批次数和耗时。推理时间取模型回执，计划时间从调用规划器到取得回执，均给出中位数和 P95。计划时间不含模型加载、文件处理、网页传输或设备执行。所有计划均为 `executed=false`。`mentor` 只表示需要进一步处理，不代表已创建预约。

### 用一份房间目录连续试用

适合在同一台 Linux 机器上反复试不同的表达。模型只加载一次。服务端固定房间与已登记设备，客户端只提交一句原话，不能改房间、传入读数或指定动作。使用与上节相同的本地模型和整屋包，两个终端使用同一普通用户。

先从现有易来发现目录 `SCAN` 选出 `ROOM_ID` 对应的完整房间。将 `PRIVATE` 指向仓库与扫描目录外的私有短路径。若有已验证的房间场景名单，导出时可增加 `--scenes "$SCENES"`。导出文件只保留名称、类型及通道结构，不保留网关地址、标识或实时读数。

```bash
export PYTHONPATH=src:scripts
install -d -m 700 "$PRIVATE" "$PRIVATE/sock"
python -B scripts/home_base_from_scan.py --root "$SCAN" --room-id "$ROOM_ID" \
  --catalog-only --output "$PRIVATE/catalog.json"
```

把导出回执的 `sha256` 记为 `CATALOG_PIN`，与 `ROOM_PIN` 一起交给两个终端。第一个终端启动服务，看到 `ready` 后再试用。以下示例最多接受 100 次连接或等待 600 秒，先达到的限制生效。

```bash
python -B scripts/home_base_room_service.py serve \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --digest "$ROOM_PIN" \
  --directory "$PRIVATE/sock" --catalog "$PRIVATE/catalog.json" \
  --catalog-sha256 "$CATALOG_PIN" --seconds 600 --requests 100
```

第二个终端逐次提交。请将示例里的设备名换成目录中的名字。

```bash
export PYTHONPATH=src:scripts
printf '%s\n' '把阅读灯调到六成，壁灯保持原样' | \
  python -B scripts/home_base_room_service.py ask --directory "$PRIVATE/sock" \
    --digest "$ROOM_PIN" --catalog-sha256 "$CATALOG_PIN"
```

核对 `plan.route`、`plan.steps` 和 `plan.preserve`。查询只返回应查的对象，`mentor` 只建议转交，所有结果均未执行、未预约、未发送到云端。`planner_ms` 包含本次规划与复核，不包含首次加载、客户端启动、网页或设备耗时。目录文件在规划前后均要与原摘要一致。若重新扫描后设备变动，请另存新目录并重新启动服务。服务不会监视扫描目录，也不会自动采用新设备。

### 从已经登记的办公室读取目录

已有办公室安装时，可以用 `scripts/home_base_registered_room.py` 同时读取本机自动扫描结果和员工已登记的设备。使用原安装用户，在受保护的目录运行已核验的脚本。此命令依赖办公室安装器的自动扫描服务，默认从扫描结果选取登记的当前房间名。它只请求一次本机认证查询，不重新扫描、不修改服务、不控制设备。

导出时，工具在查询前后核对同一个网关、房间编号、设备登记、通道集合、员工绑定、批准状态和进程。扫描必须处于有效期内，原始清单与重建的配置一致。扫描缺失、过期、恰逢切换且内容不一致、任何登记设备缺失或离线时均不导出。遇到扫描更新，可等下次扫描完成后重试。不要拿上一次的目录冒充最新结果。

下面是 Windows PowerShell 示例。先把 `$env:EXPORTER` 和 `$env:BINDING` 设为本机脚本和员工绑定文件的绝对路径，`$env:PRIVATE` 指向仓库外仅当前用户可读写的已有目录。可选的 `$env:ROOM_ALIAS` 只替换当前房间的显示名称，不能与其他房间或设备重名。用二进制方式保留输出，不在控制台显示房间目录。目标文件必须还不存在。

```powershell
$runtime = Join-Path $env:LOCALAPPDATA 'MossWork Office Gateway\runtime\python.exe'
@'
import hashlib, os, subprocess, sys
from pathlib import Path
env = os.environ
cmd = [sys.executable, "-I", "-B", env["EXPORTER"], "--binding", env["BINDING"]]
if env.get("ROOM_ALIAS"):
    cmd.extend(["--room", env["ROOM_ALIAS"]])
data = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL).stdout
with (Path(env["PRIVATE"]) / "catalog.json").open("xb") as out:
    out.write(data)
print(hashlib.sha256(data).hexdigest())
'@ | & $runtime -I -B -
```

将这份私有文件传到上面的本地规划主机，核对两端 SHA-256，使用新摘要作为 `CATALOG_PIN`。文件包含当前房间内获准读取的设备登记名、显示名、产品类型和通道编号。其他房间只保留名称，供本地核对用户是否点到了别处。它不包含地址、设备编号、凭据、实时状态、场景或其他房间的设备。即使扫描发现了更多设备，导出也不增加员工的可用设备。

此目录只反映导出时的扫描结果。改名或增减房间后需重新导出并按新摘要重新载入。网关没有登记的房间、使用者的临时叫法和相对位置仍可能无法识别。登记范围也不能证明房间中没有其他设备。

若需同时接受设备登记名与显示名，在上面的 `serve` 和 `ask` 两条命令中都加上 `--registered-names`。Python 客户端向 `ask` 传入 `registered_names=True`。此模式使用独立的会话标识。默认模式不变。

- 模型仍收到原话。仅对明确出现的登记名，在本次题目中用该名字表示对应设备。每台设备依然只占一个位置，数量和能力不变。没有按动词替模型选动作。
- 原始计划先按出题目录校验，随后将动作和保持项中的设备名还原为显示名。`request_binding` 对应本次出题视图，外层 `binding` 对应原请求及还原后的计划。离线复核外层摘要时须保留当次请求编号，新建请求会产生不同编号。
- 名称与其他设备、房间或场景冲突时拒绝载入。同一请求用两套名字同时指向同一设备时拒绝该请求。只支持登记过的明确名称，不根据相似字、简称或习惯推断设备。这里没有联动现场写入。

若要离线核对与原办公接口的衔接，使用 `ask_with_packet` 保留本地私有的请求与回执。命令行可对 `ask` 增加 `--with-request-id`，取得 `request_id` 和 `answer`，与当次原话、会话标识和协议版本一起保存。默认输出仍只有答复。只在本机受保护的目录保存这些资料。

`home_base_office_room.project_session` 用原始请求、答复、可信的模型与目录摘要、模式和独立观测，检查能否转换为旧接口的单项建议。该测试适配器仅处理亮度、色温、位置、背光和触点。电源、多步或含保持项的计划不会在这里拆开执行。摘要可以检查对应关系，不能证明权限。此函数不发命令，也不提供实物控制凭据。

### 设备名含有地点时，怎样检查 9B 的判断

`scripts/home_base_name_context.py` 是单灯离线对照。先用可信房间目录的 `_registered_names` 和 `_view` 建立本次显示名或编号视图，再用 `from_snapshot` 建立对应的 `room`。仅对原话完整点名一盏灯且没有灯组候选的请求，调用 `questions(room, text, arm=...)`。调用方先排除灯组和混合别名。三组结果分别送入相同的冻结评分器，不能按答复择优，也不作为执行入口。

| 实验 | 输入变化 |
| --- | --- |
| `original` | 原来的范围、对象、整句三道题 |
| `context` | 向每道题的上下文增加本房间登记的完整名称和单独核对外部地点的说明 |
| `question` | 只把名称与说明放在每道题开头 |

保留用户原话、已登记房间、选项顺序、动作和整句复核。每种输入记录摘要，分别对照完整计划、定位错误、额外写入和漏判。同步比较两类样本，一类是灯名自带位置词，另一类是用户另外指定了不同房间。还要检查否定、引用、未知设备和新家庭的名称。只报告整句结果，单题答对不代表整句可以执行。

### 全屋开关灯的房间名复核

房间已经登记，遗漏目标检测器仍可能把房间名中的几个字标成另一个设备。遇到这类漏答，先看 9B 的动作和整句判断，再看检测器标出的原话区间。单独看最终的停止结果，无法区分两种原因。

`scripts/home_base_room_address.py` 提供独立的离线对照，沿用原来的模型权重。仅在当前房间至少有三盏灯、房间名完整出现一次、没有点名设备、场景、其他登记房间或候选灯组，也没有检测到延时的情况下，使用带房间标记的复核流程。原话和 9B 问题不变。如果第一次检测的可疑片段全部落在这个房间名里面，就让看得见登记位置的另一份检测器重新检查整句话。第二次仍有疑点，或者第一次已标出房间以外的片段，都保留原来的否决。每次复核绑定当前输入，结束或异常后清除绑定。

调用 `prepare(model, root, directory, parent)` 时提供匹配的基座、整屋包、已核验的复核包目录和复核包摘要。使用返回的独立版本标识、训练记录及工厂构造函数进行比较。复核包必须包含房间名检测权重。独立运行时还需带上灯组识别、灯具和现场预览三个依赖模块。用原包对应的源码运行，保留既有的成对复核。对照时核对逐批问题摘要，检查原动作、撤回、用途、地点和最终建议，不要只比通过数量。全屋操作必须由 9B 同时选定全开或全关以及立即操作整个房间，且计划逐项等于本房间全部已登记灯具的同向操作。该入口没有发令能力。

验收分两步。先对照整份计划核对目标、动作、数值、保留项和转交决定。再用合成的开关初态，分别检查查询、单设备、点名灯具、群组和场景接口能否完整表示结果。已有的单设备接口只支持明确位置的窗帘调节，不能从校准标记推断开合方向。按共同后缀分组的灯带不能当成连续编号灯组，跨灯具和窗帘的计划也不能只提交一半。接口能表达某项建议，仍需现场授权、执行和读回才能计入实物验收。

### 让试用服务复核房间名中的可疑文字

`scripts/home_base_named_room.py` 是可选的本地预览入口。它复用上一版整屋包、双灯更新和客户端，沿用原来的登记名、灯组和房间选项。旧入口仍按原来的清单加载。新入口需要独立的清单摘要，客户端不能用旧会话代替。

**准备清单**　使用已核验的双灯更新摘要和带房间标记的独立检测器训练回执。在私有目录内把 `manifest(update_sha, ckpt=report["ckpt"], design=report["design"], chars=report["chars"])` 返回的原始字节单独保存，另行核验和传递其 SHA-256。清单绑定六份程序、父更新、独立检测器的权重摘要、训练设计和词表。不要把词表、权重或训练回执提交到 Git。启动时会重算清单，并复用原有的模型、房间和更新校验。

```sh
umask 077
python scripts/home_base_named_room.py \
  --model "$MODEL" --bundle "$ROOM_KIT" --review-update "$PAIR_UPDATE" \
  --recipe "$RECIPE" --digest "$RECIPE_SHA" --weights "$ADDRESS_WEIGHTS" \
  --catalog "$CATALOG" --catalog-sha256 "$CATALOG_SHA" \
  --directory "$PRIVATE_SOCKET_DIR" --seconds 600 --requests 100
```

Linux 客户端沿用 `home_base_room_service.ask_with_packet`，传入新清单摘要和原目录摘要，启用 `registered_names=True, lamp_sets=True, room_options=True`。目录和套接字都仅供同一系统用户访问。载入服务不会创建预约、授权或设备连接。

- 只在用户点名一盏灯、未走灯组投影和口语数值改写时，把登记全名放入首批评分的房间信息。后续时间复核不追加这段信息。每批实际输入都参与回执绑定。
- 只有一句话中明确出现一次当前登记房间名，且原检测器的全部可疑字符都落在这段名称里，才用另一套模型复核。新模型仍有疑点时保留原来的拦截。其他房间、编号前缀、重复指代、与设备名重叠、房间名之外的可疑字符均不能借此消除原提示。
- 对照时分别统计完整计划、错误写入建议、漏判、原先正确但本次退步的数量。用原话逐条配对比较耗时，并单列实际加了名称信息的请求。综合题与故障诊断题可能重复，不能相加作为独立用户的成功率。

### 在同一个试用进程里核对整屋、单灯和双灯

`scripts/home_base_reviewed_room.py` 只在本机提供计划预览。服务复用一份已验证的房间包和一个 9B 评分器。客户端不能传入任意文件、选择复核版本或连接网关。现有网页和原版试用服务的启动方式保持不变。

**准备私有目录。** 将下列 15 个文件放在 Git 以外的同一个私有目录。程序保留发布版本中完整的 `scripts/` 和 `src/` 目录结构，避免不同版本的同名模块出现在搜索路径上。

| 文件 | 内容 |
| --- | --- |
| `recipe.json`、`address.safetensors`、`update.safetensors` | 上一节的登记名清单、地点模型和双灯复核更新 |
| `scope.safetensors`、`flat.safetensors`、`effects.safetensors` | 单目标范围复核、打乱训练的方向复核、处理改口时的方向复核 |
| `roles0.safetensors`、`roles1.safetensors` | 改口后只留一项的两份范围模型 |
| `dual0.safetensors` 至 `dual2.safetensors` | 两项同时保留的三份范围模型，按初始范围模型、范围组第一份和第二份的顺序排列 |
| `purpose0.safetensors` 至 `purpose2.safetensors` | 三份整句用途模型 |
| `reviews.json` | 新的清单，绑定上列文件和对应的复核代码 |

生成时调用 `home_base_reviewed_room.manifest(recipe, digests, purposes)`，原样保存返回的字节。第一个参数是已核验的 `recipe.json` 摘要。第二个参数将模块常量 `PARTS` 中的每个名字映射到权重摘要。第三个参数按文件编号传三个对象，每个只含训练记录中的 `digest`、`design`、`chars`。全部摘要均为小写 SHA-256。发布时单独核验清单摘要 `REVIEWS_SHA`。不要从待验目录重新生成可信摘要。

```bash
umask 077
export PYTHONPATH=src
python -B scripts/home_base_reviewed_room.py verify \
  --model "$MODEL" --bundle "$ROOM_KIT" --reviews "$REVIEWS" --digest "$REVIEWS_SHA"
python -B scripts/home_base_reviewed_room.py serve \
  --model "$MODEL" --bundle "$ROOM_KIT" --reviews "$REVIEWS" --digest "$REVIEWS_SHA" \
  --catalog "$CATALOG" --catalog-sha256 "$CATALOG_SHA" \
  --directory "$PRIVATE_SOCKET_DIR" --seconds 600 --requests 100
```

`verify` 只校验模型和复核包。Linux 下 `serve` 另行核对房间目录和已创建的 0700 套接字目录。出现 `ready` 后，同一系统用户在第二个终端以原客户端提交一行原话。

```bash
export PYTHONPATH=src
printf '%s\n' '这个房间都有哪些设备？' | python -B scripts/home_base_room_service.py ask \
  --directory "$PRIVATE_SOCKET_DIR" --digest "$REVIEWS_SHA" --catalog-sha256 "$CATALOG_SHA" \
  --registered-names --lamp-sets --room-options
```

**如何对照。** `home_base_scope_contrast.fit` 只续训通用范围模型。每组八条依次为两项肯定、否定只做一项的两种语序、强调不遗漏、只做首项、只做末项、全部取消及另一种不应操作的请求。训练时每步取 32 条打乱后的新例和 32 条旧例。另传不含标签的测试编码用于排除重叠。

`home_base_both_scope.bind` 在整份计划复核前选择范围模型。须恰好点名两盏不同的灯、没有数值参数，原始四道题共同提出两盏灯立即开关的完整草案，三份新判断也都明确认为两项有效。其余情况沿用原选择。只替换范围判断，继续进行地点、遗漏、撤销、方向和整句用途等复核。不重试、不补动作。验收应同时覆盖单目标、两目标、取消、转述、额外设备，以及保持对象和错误目标的回归。

### 双灯登记名的离线对照

`home_base_pair_context.questions(catalog, text, context=False)` 重建两盏独立灯的首批四道题。输入目录只用已验证的能力清单。对照组传 `context=True`，在每道题的房间信息里加入两盏灯的登记名称和地点说明。保留用户原话、两盏灯的先后次序、每道题的选项和整句复核。测试时把实际提交的批次摘要与重建结果逐一对照。延时复核和灯组投影不使用这一变化。

换设备顺序、对调主次和有无标点分别评估。除开关和调光外，核对保持项是否完整。单独统计反悔、引用、跨房间、第三个未登记对象和未来时的错误写入建议。此实验不改变单灯试用服务或现场插件。

### 双灯指令中分清保持、撤销和开关方向

`home_base_pair_review.experiment` 是独立的离线对照入口。提供封存的房间更新、单灯位置检测器和两份带摘要的本地权重。它返回对照标识及 `individual_factory`，由 `home_base_set_session.build` 在 `room_options=True` 时使用。先调用原来的目录、别名和灯组检查。只有两盏分别点名的灯进入这项对照。一次评分同时问范围、两盏灯的动作和整句意图。只在范围和整句问题里增加登记名称和地点说明，以免影响每盏灯的动作选择。原来的延时判断独立保留。

1. 确定复核模型。仅当主模型明确要求现在改变一盏灯、另一盏保持，原范围模型却选了相反的灯时，才考虑新范围模型。新的范围模型、两份原有的灯具范围判断和原方向模型必须同时支持主模型的分配。选择完成后只走一遍原完整检查。撤销模型、地点核对、设备遗漏检查及原置信要求均保留。
2. 检查最终方向。原检查可能从互相冲突的初始动作中识别出用户撤销后留下的一项。对于只给一盏灯设置电源、另一盏保持的最终建议，如果撤销模型认定了同一个保留目标，再检查开关方向。要求独立模型的联合判断和两盏灯各自的判断都与计划一致。若无法确认，整份建议停止，动作、保持和撤销列表同步清空，保留原回执摘要。复核不能反转动作或补发指令。
3. 分开验收。分别报告改对的完整计划、错误写入建议、原来正确而现在停下的请求。把同一目标的开关方向对调，只测复核能否发现错误。该项不能当作真实 9B 从原话生成了正确计划。新评估仍限定在私有权重、模拟目录和无执行接口的环境，现有员工插件及试用服务保持原版本。

### 对部分撤销单独复核

`home_base_revision_panel.experiment` 在原双灯实验之外增加一组离线对照。两组使用相同的用户原话、四道评分题和选项。实验不按关键词或固定句式判断用户要撤销哪项，也不为被拒绝的计划重新请求评分。

- **进入条件**　原话里有两个不同的灯名，没有数量参数。原撤销模型和两份独立训练的范围模型都要明确判断只剩同一盏灯。方向模型还要同时确认这盏灯的电源目标，以及另一盏灯保持原状。任一处不确定、相互矛盾或不适用，整条请求走原双灯实验。
- **复核过程**　选定方案后只评分一次。新方案继续使用原有的位置、遗漏对象、动作数量和撤销检查。三份范围模型中更新两份，三份整句分类器中也更新两份。原方向检查之外，再核对最终计划和进入时的目标、方向、保持对象。若最终方案有冲突则停止，清空所有动作及相关保持和撤销记录。复核程序不产生新动作。
- **验收方法**　在同一份 9B 评分上先单独比较方向模型，再分别更新整句分类和范围判断，最后合并。比较每次变化是否找回了原来遗漏的请求，或丢失了原先正确的计划。新指令在评分前确定期望结果。同时送入同一套原始评分题，检查两组实际提交的题目和每个选项的分值。故意注入错误上游建议的测试单独统计。
- **适用边界**　当前实验只返回建议。保留未完成的请求，不能把停止算成正确控制。模型及回执仍在私有目录中。仅凭这次结果不能启用员工网页控制、修改已登记的权限或推断真实设备的响应时间。

#### 比较同一批改口样本的两种训练顺序

`home_base_effects_contrast.fit(parent, anchors, contrasts, held, seed=..., together=..., epochs=..., seconds=...)` 在单线程 CPU 上复制并续训方向复核模型。原模型保持冻结，9B 和评分题不变。旧例和新例均传入编码与标签对，留出集 `held` 只传编码，用于在遮去灯名并忽略空格、标点后排除重叠。

每组 20 例，按两盏灯各自开或关的四种组合排列。每种组合依次覆盖仅留第一项、仅留第二项、两项都做、全部撤销和另一种不应操作的说法。每步取 32 条相同的旧例和 40 条新例。`together=True` 每步取两个完整组，`False` 在每轮打乱新例。旧例同时对照原模型的分布。固定随机种子和总步数，分开报告完整计划的得失和故意反转方向时的检出率。方向正确仍可能选错灯。

#### 目标相反时停止整份建议

`home_base_revision_panel.experiment(..., guard_target=True)` 使用单独的实验版本，默认关闭。仅在未达成完整共识、原流程建议只开关一盏并保持另一盏时再检查目标。原话须恰好点名两盏不同的灯且不带数值参数。如果撤销模型、旧范围组至少一个模型和更新范围组至少一个模型都明确指向本应保持的那盏灯，返回 `revision_target_conflict`，清空动作、保持和撤销记录。两组模型可能共享训练材料。

这一步不调换目标、不反转动作、不重新请求 9B。按相同输入和原始分数逐条核对，分别统计拦下的错误、误拦的正确计划和仍然放过的错误。应执行的请求被拦下仍计未完成。

### 用一次 9B 计算比较两盏灯的最终动作

`scripts/home_base_pair_intent.py` 只做离线比较。冻结原模型和四道评分题，按范围、先提到的灯、后提到的灯、整句用途的顺序保存四份特征。先核对原始分数与计划能否复现，再比较新判断。这里的先后顺序指用户说出名称的顺序，与网关编号无关。

1. 在模型所在主机把 CPU 特征排成 `[N, 4, H]`，`bindings` 依次给出每批原始问题的唯一摘要。每个训练记录为 `[从零开始的行号, 问题摘要, 目标]`。当前无操作的目标用 `null`，其余为按提及顺序排列的两个值，取值为 `on`、`off` 或 `preserve`，至少一项是开或关。冻结有序训练记录的摘要，评测标签单独留存。
2. 分别用 `fit(rows, bindings, records, parent=..., training=..., view=...)` 训练两套线性分类器。两套都用范围和用途判断是否操作、是否两盏都动。`individual` 用相同的范围和用途判断单独留下哪一盏，并分别从每盏灯的问题判断方向。`paired` 用两道灯具问题的联合特征判断留下哪一盏及各自方向。只在确实应操作该灯的行上训练它的开关方向。
3. 用 `evaluate(models, rows, bindings, parent=..., training=..., view=...)` 对留出集评分。核对每个输出与原批次、主模型及训练版本的关联。需要的判断打平时不提出动作。分别统计目标与方向、原流程的完整计划，以及两者分歧时会增加的错误和损失。即使两套结果一致，也可能漏掉用户另外要求操作的设备。不得用局部答案补发被原流程拦下的动作。

### 用原版插件复核全屋灯具、编号灯组和已登记场景

`home_base_collective_session.project` 只为离线演练构造插件复核所需的候选，参数沿用点名灯适配器的原始请求、答复、原话、目录、观测、时间和三个会话选项。它不会连接现场、签发许可、替用户确认或生成场景成员动作。其他分支返回 `None`，输入损坏、登记不一致或读数过期时抛出异常。拒绝后不能换另一个模式重试。

- **全屋灯具**　模型必须列出全屋每一盏灯，所有方向相同，不含保留项、其他设备或原话中单独点名的对象。最多 13 盏。现有协议把全屋目标展开为单灯列表，只有一两盏灯时无法排除点名操作，先不转成整组。未知别名仍有可能被模型误判为全屋，所以这份候选不能直接放行。插件继续检查原话范围、成员和登记。已到位的灯保留在全组核验内，测试中只对未到位的灯发模拟包。
- **登记场景**　由测试方在请求前独立保存原版 `office_scene_plan.catalog(policy)` 的 `revision` 作为 `scene_revision`。核对时把该函数重新算出的完整目录传入 `scene_directory`。两份登记的场景名单必须一致，原话只点到一个登记名且与唯一的 `run` 目标一致。插件按本地的场景编号重算版本和成员。必须再核对成员判断、原话、登记和执行资格。只有名字的设备清单不能用来推断实际配方。
- **窗帘停止**　现有现场接口只接收位置。不得把 `halt` 改成“移动到刚才读到的位置”，也不能把已静止当成停止成功。该动作继续留在计划层。
- **编号灯组**　例如房间有书架灯 1、书架灯 2 和台灯。模型应把两盏书架灯都列出，且另外完成范围判断。默认只有从 1 开始连续编号、同一方向、组内成员完全一致的电源操作可以交给原插件复核。名称以实际登记为准，当前要求编号紧接组名。数量不符、混入台灯、只选一盏、缺范围判断或有保留项时停止。原话提到已知组名时，即使答复列出每盏灯也不转成全屋控制。未明确登记的别名和多组操作仍不支持。
- **按共同后缀选灯**　离线测试时可在 `home_base_collective_session.project` 和 `home_base_site_review.review` 显式传入 `selected_families=True`，默认关闭。例如东壁灯和西壁灯的组名是壁灯。要求模型同时给出组范围判断和完整、同向的成员计划。原话涉及其他设备、遗漏一个成员、选中全屋或组名含糊时停止。目录至少要有一盏组外灯，总数最多 13 盏。

预览适配器按完整灯具清单的登记标签排序，用清单摘要和成员位图表示明确选中的灯具。原版插件按当前读数重算清单并独立验证成员。改名或增删灯具会使旧选择失效。`selected_power` 表示这条预览路径。它没有连续编号灯组的重复执行许可，也不改变现场权限。所有组合都应分别检查应改变的灯、原本已到位的灯和不属于该组的设备。

#### 把一条查询和独立读数对应起来

在获准的现场诊断进程里加载 `home_base_read_session`。使用经核验的会话配置和本地绑定路径。原始请求、模型答复、员工身份和读数都只留在本地。模型只接收不含状态的能力目录和原话。

```python
answer = home_base_read_session.select_fresh(
    packet, reply, original_text,
    binding=local_binding_path, room=room_name, source=private_catalog_path,
    catalog_pin=catalog_digest, kit_pin=kit_digest,
)
```

调用方必须使用现场网关安装环境，确保能核对服务进程、批准、员工和会话。函数先核对答复、房间与点名范围。只有查询或清单请求可读。它向本机已登记的状态服务请求独立读数，读完再核对登记。若收到 HTTP 503，或时间戳领先读取结束时间不超过 20 毫秒，丢弃整次结果，以新请求编号重新读。最多读取四次，间隔依次为 0.35、0.7 和 1.05 秒。其他错误直接停止。禁止重发员工消息、复用旧读数或用此机制重试写入。

已有独立样本时可直接调用 `home_base_read_session.select(packet, reply, original_text, observation, room=room_name, source=private_catalog_path, catalog_pin=catalog_digest, kit_pin=kit_digest, members=registered._members(status), request_id=nonce, started=started, now=finished)`。其中 `registered` 指 `home_base_registered_room`，`status` 来自已经核实的现场登记。每次读取前独立生成请求编号，用有时区的 UTC 时间记录起止，读数最多保留 5 秒。设备缺失、离线、目录不符或任一所需字段无效时不得返回部分结果。`None` 表示请求不适用，异常表示未通过核实。成功时仅返回点名字段或清单，不能据此授权设备写入。

首次登记仍完整核对原批准链，记录本次进程内的文件摘要。每次重读前和返回有效结果前，`registered.recheck` 一次检查全部相关路径的访问权限，逐个核对文件、服务进程及启动时间、监听端口、员工会话和当前批准。撤销批准、替换文件、服务重启或更换设备都要求停止。不得接受浏览器传入的登记快照。返回前再按当前时间检查样本年龄。这项诊断在独立进程里进行，耗时与原员工助手的网页响应分开记录。

#### 用现场目录检查影响范围

`home_base_site_review.review` 复用原插件的登记和成员检查，只返回路径、目标数、待变更数、保留数、场景常设批准是否匹配。只在获准的本地诊断进程中使用，禁止访问写端口。目录只含房间、登记场景名和设备能力，去掉读数、凭据和硬件标识。目录、请求原文、模型答复、现场读数和版本摘要分别留在本地私有目录。

1. 请求前独立固定经过核验的模型包摘要、能力目录摘要和场景目录版本。使用启用了登记名、灯组和房间选项的会话。保留每条原始请求的随机编号，并将输入和答复逐条配对。
2. 在现场加载原生 `room_scene` 模块及当前员工绑定。独立读取同一房间，使用现场当前 UTC 时间检查样本，最长允许 5 秒。调用 `review(request, answer, text, observation, native=room_scene, policy=binding, scene_revision=revision, source=private_catalog_path, catalog_pin=catalog_digest, kit_pin=kit_digest, room=room_name, now=now)`。任何异常都要停止这次复核。
3. 只有 `named_power`、`numbered_power`、`all_power` 和 `scene` 有目标数。场景逐项比较登记配方和读数，尚需独立完成成员评分。其他写入返回 `unsupported`，不能解释成已经到位。`mentor` 只表示建议转交。现场复核不签名、不创建预约、不发送设备指令，也不证明员工网页已经部署该模型。

完整计划是否正确、现场复核是否匹配、网页是否实际执行并复读，分别计数。一次诊断结束后另取新样本核对设备状态，不能拿同一份缓存作为独立结果。

单独运行 `tests/office_collective_native.py` 需要原版现场程序和员工插件的干净检出，版本分别为 `7fa1e7d8` 和 `fd3cab84`。使用装有插件依赖和 pytest 的 Python。设置 `LDM_FIELD_ROOT`、`LDM_PLUGIN_ROOT`、`LDM_ROOM_KIT_SHA256` 和下列三个仓库外文件的路径，每个文件另设同名加 `_SHA256` 的摘要。只使用 R966 的合成房间和冻结顺序。

| 环境变量 | 必需的输入 |
| --- | --- |
| `LDM_ROOM_CATALOG` | 13 个合成节点的遮蔽目录，含两条合成场景名 |
| `LDM_ROOM_TURNS` | 独立保存的 24 条原话，JSON 数组 |
| `LDM_ROOM_RECEIPTS` | 每行按顺序保存序号、请求、答复和耗时的 JSON 数组 |

```powershell
& $webPython -I -B -m pytest --noconftest -p no:cacheprovider -q tests/office_collective_native.py
```

测试只允许访问自己创建的回环网关。用原版设备读取程序查询拓扑和状态。整组用原插件复核范围和成员，由测试程序写模拟灯。场景用临时员工、登记和 SQLite 账本运行原插件，逐项判断与写入回执由测试程序提供，网关按实际收到的包修改模拟状态。独立读回后由测试程序恢复。另行评估真实逐项评分时，保留原抽样时间和完整场景版本，不把历史模型答复当作当前可用的执行授权。这些测试不覆盖浏览器、现场签名、真实网关和设备延迟。

#### 用同一份 9B 做场景选择和成员评分

`tests/office_collective_bench.py` 还提供 `exercise`。这一入口在隔离进程内重走整条模拟链路，不使用历史投票。加载上述两个版本的 `site_lamp_status`、`ldm.home_mock` 和 `office-lamp`，从 `caf4bd3b` 只取 `scripts/home_registered_scene.py`，校验其 SHA-256 为 `2e2d568466fbda83cc0ceda697dba50c5689b1c842bb670cd568f3d73d99bb1d`。使用已校验的私有包和原始合成请求。这个进程不能接入外网或现场设备。临时目录和临时端口由夹具创建。

1. 用 `home_base_reviewed_room.prepare` 取得 `training, build`。像该模块的 `load` 一样加载一次本地 `score`，把 `build(score)` 交给 `home_base_room_service.responder`。三个会话选项全开。`ask(text)` 每次新建原始请求，直接调用该函数，返回原请求和校验后的答复。
2. `exercise(doc, opts, text, ask=ask, assess=assess, changes=n)` 接收遮蔽目录、相同的会话参数和一条合成场景原话。`opts` 只包含目录路径、目录摘要、包摘要、房间名和三个会话选项。把 `assess(raw, frame)` 定义为 `member_advice(home_registered_scene, score, raw, frame)`。每次只为未到位的成员评分，保留原话、登记定义和当次观察时间。出现平票或无效概率时停止，由原插件检查每个动作和设备。
3. 分别用 `n=15, 1, 0` 各跑两轮。第一条合成配方的目标为四灯全关、窗帘 50%、十路触点断开。它在读入模型选择前由测试方登记，与办公室场景设置无关。核对 `verified_writes == packets == n`、`at_goal == 15`、状态已验证、其余参数未变、独立复读全部相符、重投零新增包、测试后恢复。零变化时不应出现成员评分。
4. `elapsed_ms` 从向同进程的基模提交原话前开始，到原插件完成整屋复读并返回为止。随后才做测试方的独立复读、同一编号重投与还原。计时不含加载模型、浏览器、外部传输或实物动作。

### 让常驻基模的点名灯方案走原版插件和执行程序

`home_base_lamp_session.project` 接受一份常驻服务的请求和答复、可信目录与模型摘要、原话、房间、独立的近期观测和当前时间。它只做离线核对，不加载控制凭据。原有 `home_base_office_room.project_session` 仍用于单项属性，拒绝将多项请求拆成单项。

两种回放入口都由调用方显式指定 `registered_names`、`lamp_sets`、`room_options`。默认全部关闭。复核新版整屋试用时三个选项都设为 `True`，并保留 `ask_with_packet` 返回的原请求和回复。不能根据来包猜测选项或换模式重试。单项接口遇到已登记场景时返回 `None`，未知目标触发错误。两种接口均不接收经过灯组范围复核的动作。下方原版插件的专项演练继续使用原来的两项选项。

- 请求必须对应同一份目录、原话、会话选项和请求编号。按原话中出现的登记名或显示名核对每个动作和保持项。只处理点名一盏或两盏灯的计划。没有明确成员的全屋、灯组和位置请求不能从这里转成单灯操作。原话中提到其他已登记房间、显式等待时长或数值不符时停下。
- 核对整份目录和五秒内的观测，保留所有灯的电源、亮度和色温。输出 `goals` 包括已到位的目标，`preserve` 保留明确不动的对象，`changes` 仅含还需改变的项目。调光对象熄灭时整条停下，不推断应先开灯。所有校验都在给出第一步之前完成。
- 下方独立演练覆盖点名开关、开关加保持、双灯电源、另一盏调光配合开关。模拟网关只按收到的包改变状态。独立读取整组灯并核对每个字段。发出第二步前，要求第一步有匹配的回执、网关确认和完整读回。中断或回执缺失时停下，另由测试程序按实测状态恢复。对所有正常提交重投相同编号，核对没有重复写包。

在与「用原版插件和执行程序复测开关」一节相同的干净检出和解释器环境中，另外设置以下进程变量。

| 变量 | 来源 |
| --- | --- |
| `LDM_LAMP_CATALOG`、`LDM_LAMP_CATALOG_SHA256` | 仓库外的遮蔽目录及其可信摘要。灯的显示名和登记名要与四灯模拟房间相同 |
| `LDM_LAMP_KIT_SHA256` | 已核验的房间模型包摘要 |
| `LDM_LAMP_TURNS`、`LDM_LAMP_TURNS_SHA256` | 私有 UTF-8 JSON 数组和另行保存的文件摘要 |

每行是 `[原话, [首次请求, 首次答复], [复测请求, 复测答复]]`。两份原始请求均由 `ask_with_packet` 开启 `registered_names=True` 和 `lamp_sets=True` 获取，保留各自编号。先冻结原话及预期，按正序和倒序各采集一次，再按原话配对。不要把预期值放入这个文件。重跑用于测量稳定性，单次规划接口只需一份答复。

```powershell
Push-Location -LiteralPath $FIELD
try {
    & $BASE_PYTHON -B -m pytest --noconftest -p no:cacheprovider -x -s --tb=no -q "$BASE/tests/office_lamp_session_native.py"
} finally {
    Pop-Location
}
```

只有进程成功退出且出现 `offline_session_release_replay` 完整汇总才计数。每句话分别使用默认、全开、全关三种模拟初态。单列两步操作的中断、登记变更、第一步或第二步回执丢失。应另行核对模型计划与预期是否一致。两次模型输出相同不能证明理解正确。此演练没有经过员工浏览器、现场授权、独立语义复核、实物或预约系统。

### 在一次模拟员工请求中实时规划、独立复核和恢复

这条隔离测试专门验证点名两盏灯、只改变一盏电源、另一盏保持原状的请求。它复用上面的独立检出和四灯模拟房间。使用封存的模型包、合成身份和夹具密钥。办公室在用的员工网页和现场批准都不随测试改变。

1. 用四灯合成目录启动上面的 `serve`，加上 `--registered-names --lamp-sets`。旧四灯方案的客户端和服务端都保持 `--room-options` 关闭。测试 R963 整屋模型时，两端都加上 `--room-options`，并使用同一个去掉实时状态和身份的能力目录。由已认证的父进程独占下面命令的标准输入和输出。每行发送一份由 `home_base_room_service.packet` 生成的完整请求，读取一行答复。每次使用新编号。传输只使用私有管道及已有的本机套接字。
2. 另起以 `scripts/build_mentor_native.py --keep-review` 构建的独立复核进程。它并行判断两个设备的角色和单个目标的开关方向。后者只看到原话，看不到第一份计划和灯态。
3. 在私有 pytest 驱动中用 `pytest_plugins = ["test_absolute_lamp_field"]` 加载夹具。从 `office_keep_resident_native` 导入 `web_process` 和 `exercise`。在 `with web_process() as send` 中逐条调用下方函数。两个模型回调都收发完整字典。先冻结原话、初态与预期，将预期保留在驱动端，勿传给模型和插件。

```bash
PYTHONPATH=src:scripts python -B scripts/home_base_room_service.py pipe \
  --directory "$PRIVATE/sock" --digest "$ROOM_PIN" --catalog-sha256 "$CATALOG_PIN" \
  --registered-names --lamp-sets --requests 48
```

```python
result = exercise(
    send, lamp_group, request, tmp_path, monkeypatch,
    text=text, room=room, catalog=catalog, catalog_pin=catalog_pin, kit_pin=kit_pin,
    planner=room_pipe, reviewer=review_pipe, initial=initial,
)
```

`home_base_keep_session.Turn` 只产生建议。核对原话、目录、四灯读数、请求编号及两路意见后，已到位的请求可以结束。需要变更时，重新读灯，再用同一原话获取第二份计划。读数或目标有变化就停下。独立复核未通过时，不拆成单灯重试。

测试整屋模式时，给 `exercise` 传入 `room_options=True, context_devices=non_lamps`。按目录构造九台非灯设备的合成状态，四盏灯的状态由模拟网关提供。两次都要求整个目录一致、设备在线。复核必须针对完全相同的首份读数。两次读取之间允许照度等传感器读数变化，插件仍逐一比对执行器状态及绑定。非灯设备只能提供上下文，这项测试没有验收它们的写入。

用同一组预先固定的输入比较两种先后顺序。默认先取数再规划。加上 `intent_first=True` 时，先根据原话与固定目录规划，随后读取状态。这一轮规划不含设备读数，也不能用于签名。首份读数须晚于规划返回，且从开始规划到使用这份读数不超过 5 秒。独立复核结束时再检查首份读数的 5 秒有效期。需要操作时，两组都在重新读取后用新请求编号再次规划，插件对签名所用的读数仍要求在 2 秒内。过期即停止，不更新旧读数的时间，也不重发设备指令。

隔离驱动替换了插件的取数、模型和复核接口，保留原中间件、签名和执行程序。未进入二次规划的请求可以额外发一条独立模型请求检查稳定性，须与同一员工操作中的复核分开统计。测试完成和答对指令分开计数。

只有模拟变更才经过插件签名、回环 HTTP 和执行程序。测试逐项读回四灯的开关、亮度和色温，恢复初态，核对重复提交没有增加写包。每条变更连同恢复应有两个写包，其他情况为零。另按预期核对首份计划、实际目标和回复。测试进程成功只说明这些协议检查通过。将陈述误判为查询、原本要执行却没有动作、正确拒绝误操作，要分别计数。计时从驱动提交到收到插件结果，包含跨机传输和重复提交检查，不含恢复、浏览器或真实网关等待。

#### 独立复核能否与首轮规划并行

在同一个隔离的 R963 进程中交替测试两种顺序，四灯状态和其余设备上下文保持一致。用同一提交构建两个只读复核程序。串行包使用 `--keep-review`，并行包使用 `--overlap-keep-review`。解包后核对除入口和新增的 `mentor/keep_overlap.py` 外，每个模块都相同。不得同时指定其他复核实验选项。

串行组使用前一节的 `intent_first=True`。并行组同样先做意图规划，改变的是复核何时开始。在已认证的隔离父进程中，为一个调用者使用一条独占的私有复核管道。每次请求单独建立以下上下文。给 `send_start` 传入字典时只写一行 JSON 并立即刷新，不等答复。给 `finish_and_read` 传入字典时写入第二行并读一行答复。父进程负责传输超时、大小限制和错误关闭。任何错误都要结束这条管道，不能重发员工指令。

```python
from ldm.mentor.keep_overlap import overlap

with overlap(room_pipe, send_start, finish_and_read) as (plan, review):
    result = exercise(
        send, lamp_group, request, tmp_path, monkeypatch,
        text=text, room=room, catalog=catalog, catalog_pin=catalog_pin, kit_pin=kit_pin,
        planner=plan, reviewer=review, initial=initial, room_options=True,
        context_devices=non_lamps, intent_first=True,
    )
```

仅当原话点到两盏登记灯时，预先启动两项独立语言判断。第一行只有协议版本、首轮请求编号和原话，两个判断函数只接收原话。第二行绑定同一编号及插件实际生成的复核请求。核对原话、不同的复核编号、真实采样时间和四灯读数后，仍按原协议校验两份意见。没有复核请求就显式丢弃，不能将结果带入下一轮。两次 9B 规划、现场签名及回读条件不变。是否需要改变灯态仍由模型与新读数共同确定。

计时按实际需要改变、已经到位、未进入单灯复核分别统计。逐条交换两组的测试顺序。单列插件返回时间、等待复核的时间和丢弃未使用结果的时间。退出上下文前可能还要等未使用的复核任务结束。提前启动会占用计算资源，不能只看成功操作的时间就决定在员工网页中启用。

另一个实验在 DGX 收到首份 9B 计划、完成会话与答复校验之后，立刻启动必要的语言复核。规划与复核进程各自独立。这样可以利用把计划传回网页、读取状态和发回复核请求的时间。下例在规划侧受信任的父进程运行，调用者负责检查已登记的模型和目录摘要，使用与 `exercise` 对应的独占管道。

```python
from ldm.mentor.keep_overlap import after_plan

service._validate(packet, pinned_session_key, lamp_sets=True)
checked = service.unpack(packet, planner(packet))
with after_plan(packet, checked, send_start, finish_and_read) as review:
    send_plan_to_plugin(checked)
    query = receive_review_or_end()
    if query is not None:
        if review is None:
            raise ValueError("unexpected_review")
        send_review_to_plugin(review(query))
```

`service` 指 `home_base_room_service`。上面三个与插件通信的函数由隔离驱动提供。适配器只在首份计划完整指定一盏灯开关、另一盏保持时启动独立复核。无论是否启动，原计划都原样交给插件。复核进程只收到原话与编号，稍后才用当前请求和采样绑定结果。退出上下文后，确认请求重新走原 9B，不能再触发预先复核。保留 5 秒样本时限和 2 秒签名时限。

比较时用同一个受信任的父进程和同一套模型重新测串行组。分别检查同一句原话的计划、复核结果、发包数和最终读数。将任一组未执行的样本计入应操作总数，只在双方都成功的子集报告配对提速。不要把跨机测试的计时直接当作办公室局域网的响应时间。

#### 在 DGX 本机核对第二份读数的有效期

用 `tests/office_keep_deadline.py` 在隔离进程中测量。输入只有一台本地 9B、一个独立复核进程、固定能力目录和合成设备。把 `fd3cab84` 的 `plugins/office-lamp/native_review.py`、`lamp_score_receipt.py` 两份 Git 原始文件放在同一临时目录。加载器先校验各自的 SHA-256。后一个文件也与 `7fa1e7d8` 现场程序中的版本逐字节相同。不要用带有工作区自动换行转换的副本。

在 `tests`、`scripts` 和 `src` 都可导入的隔离进程里按下例逐条运行。每次构造新会话。沿用上文的受信任本地 `planner` 和 `reviewer`，不向任何模型提供预期答案。每次调用 `capture` 都从模拟设备重新取一份完整快照，包含采样时间、全量设备、四灯绑定和绝对开关能力。四灯的单项格式见 `office_keep_web.snapshot`。只可使用合成绑定。

```python
from home_base_keep_session import Turn
from office_keep_deadline import load_sources, measure

native, receipt = load_sources(fixture_directory)
turn = Turn(text, room, catalog, catalog_pin, kit_pin, planner, reviewer, room_options=True)
result = measure(turn, capture, native, receipt)
```

- 首次规划只看用户原话和登记目录。其余计划由其他执行路径单独验收，返回 `not_applicable` 不代表那些计划已经通过。模型意见不一致返回 `disagree`。核对目标已满足时返回 `already_at_goal`。
- 重新采样后，原生稳定性检查先核对灯具绑定、各执行器状态和采样顺序。允许照度变化。重新评分须沿用原话，重新生成请求编号。使用一次性随机测试密钥调用原版签名、绑定和验签函数，结束时销毁测试密钥。结果只包含阶段和计时。没有设备调用入口。
- `score_ms` 和 `verify_ms` 从第二份快照返回算起，前者截至二次评分返回，后者截至验签结束。两者不能相加。`age_ms` 从快照自带的采样时间算起，包含快照送达前的等待。以校验函数的判定为准，不能将采样时间改到收到决定之后。
- 分别记录模型计划是否完整、需要改变的灯是否得到有效测试回执、保持和拒绝请求是否误获回执。只把同一用户请求里的二次评分计入签名路径。若另发独立评分检查一致性，不能并入该请求的用时。
- 此项没有经过员工网页、办公室局域网转发、现场账户或真实网关。验证了回执也不等于执行。发布前仍要通过办公室实际入口复测。

#### 比较双灯复核的输出长度

将下列两个只读复核包放在不同的私有目录。它们只用于以上隔离演练。短格式有漏答，不能用它替换默认复核或员工服务。

```bash
python -B scripts/build_mentor_native.py --keep-review "$PRIVATE/reference.pyz"
python -B scripts/build_mentor_native.py --compact-keep-review "$PRIVATE/compact.pyz"
```

分别固定两个构建摘要。原版要求模型以灯名为字段逐一返回角色。短格式仍须列出提到的全部设备和整句操作形式，另外按目录顺序写出每盏灯的完整名字及一个角色字。包括未提及的灯。角色展开后再走原有检查。漏名、重名、顺序错乱、额外字段或未知角色都会停止，不切回另一个模型或格式重试。

两组共用同一份目录、原话、初态和预期，每条轮换哪一版先运行。分别记录首份计划、两路复核意见、模拟网关实际写包、四灯独立读回和恢复结果。用预先登记的目标和初态判断是否需要动作。两版都得到正确结果的变更才可用于变更耗时对照。另列漏答、误操作、仅靠执行器拦住的错误建议，以及只在一版出现的意见差异。独立复核有波动时，单次对照不足以归因于格式变化。

#### 单独验证“在下令还是在描述”和“是否有先后要求”

另一组实验保留完整的逐灯回答，只改两道已有的复核题。用 `python -B scripts/build_mentor_native.py --intent-keep-review "$PRIVATE/intent.pyz"` 单独打包，不能与短格式混用。核对与 `--keep-review` 对照包的内容差异只涉及 `pair_coverage.py` 和 `pair_review.py`。模型接收原话，先区分引用咨询、取消、状态陈述和委托。只有委托才能通过这一项。独立的时序题同时检查是否需要等待或依次执行。这两项都不决定设备或开关方向。简短口令仍有漏答，这个版本仅用于对照。

先固定每条测试的目标、保护对象、初态和应当走的路径。模型不得看到预期答案。在测试驱动核对模型请求、独立意见、网关回执、四灯读回和恢复后，将同一笔记录交给 `home_base_keep_outcome.grade`。它不会重新访问模型或设备。

```python
from home_base_keep_outcome import grade

result = grade(
    plan, opinion, trial, prior=initial_power, change=(target, requested_power), keep=other
)
```

- `plan` 是第一份整屋计划，`opinion` 是 `keep_review.checked` 的结果或空值，`trial` 是上文 `exercise` 的返回值。只根据目标与初态确定是否需要发令，不能根据测试句式的分组名决定。
- 对于不应立即操作的样本，使用 `change=None, keep=None` 并预先指定 `routes={"stop"}` 或 `routes={"mentor"}`。只有明确只测不立即操作时，才允许两者择一。转交建议不代表预约成功。
- 分开统计 `wrong_proposal`、`wrong_agreement` 和 `outcome`。错误写计划通过语义复核，即使被执行器拦住，也要报告。对已经满足的请求，须有一致的操作意见、明确的已到位答复和零写入。只有 `complete` 同时要求计划与结果都符合预期。

### 对比简短命令和状态汇报

用 `python -B scripts/build_mentor_native.py --contrast-keep-review "$PRIVATE/contrast.pyz"` 构建另一份独立复核包。与 `--intent-keep-review` 对照时，两版使用相同的模型、完整原话、设备名和候选类别。新版在语气题中给出成对例句，在时序题中明确要求检查没有时间词的条件。两项仍和原有用途、范围、位置及逐灯检查一起生效。模型不需要重写原话。打包测试会比较两份包，确认除两段提示外代码相同。

1. 固定目录、初态、保护对象和目标。将要求立即变更、目标已满足、状态汇报、引用、取消、条件和等待分别计数。把同种句法换不同设备名算作变体，另留未用于调提示的句式。
2. 只比较语气题时，延期交办也属于委托。只比较时序题时，附条件的请求不能立即执行。分别记录漏判和误放。引用、取消即使没有时间限制也不能作为操作请求。
3. 在同一批模拟房间对照前后两版。核对原始计划、复核分歧、发包、独立读回和恢复。单独报告原先通过而这次未通过的样本，以及仅因设备读数过期而停止的计划。若首份计划错误，后续拦截也不能计为完整正确。

这是离线诊断工具。两个网页助手不会加载此实验包。转交建议和实际创建预约需要各自的证据。

### 检查两盏灯是否都要改变

用 `python -B scripts/build_mentor_native.py --effect-keep-review "$PRIVATE/effect.pyz"` 构建隔离复核包，与上面的 `--contrast-keep-review` 对照。两版对语气、地点、先后顺序和单灯动作的检查相同。新包在原来的范围判断中只问一次，明确区分两盏灯都指定开关目标、一盏开关另一盏保持、一盏指定百分比亮度和其他要求。复核模型只看到用户原话。程序把四个答案映射回原类别，再核对逐灯动作，无法识别的回答按错误处理。

1. 在固定的房间中交换灯名，检查目标、方向、保持项和初态。对两盏都要操作的指令，单独记录首轮计划是否完整。此处的单灯验签流程不负责执行双灯计划。
2. 单列说到一半改口、需要按顺序做两次、先通知再操作和同时涉及其他设备的情形。给同一组样本同时报告范围判断、首轮计划、复核结果和隔离验签结果。不要把误判后被其他检查拦下的请求算成正确计划。
3. 在调过提示的题目以外另留新句式。对同一意图交换设备名后，分别统计两次都通过、只通过一次、两次都不通过。逐条检查新增的通过项和原来正确但发生退步的项目。模拟初态、测试签名和实际网关读回分别记录。

### 分开核对执行时机和每盏灯的目标

用 `python -B scripts/build_mentor_native.py --instruction-keep-review "$PRIVATE/instruction.pyz"` 构建隔离对照包。与 `--contrast-keep-review` 相比，原来同时填写“是否立即调整”和逐灯目标的步骤拆成两个并行问题。第一个只读原话，分别判断用户有无委托、能否一次完成、有无其他要求。第二个读原话和灯名，核对所有被提及的对象、每盏灯的动作和保持项。两题互相看不到答案。原有用途、语气、顺序、地点、覆盖范围、匿名目标和单灯复核仍需通过。

若要复测新房间，使用 `home_base_catalog_pair_audit.audit(request, answer, source=..., catalog_pin=..., kit_pin=..., text=..., complete=...)`。传入原请求和原答复、冻结的房间目录文件、目录和模型包的摘要、原话及本地推理函数。目录只在本机解析。审核程序按这次请求使用的名称核对目标，允许 2 至 8 盏登记灯。只比较明确指定两盏灯的普通开关计划，包括两盏都要动和一盏保持两种情形。每个问题都看不到规划器的答案。

- 先检查请求、答复和目录绑定。数据不匹配或推理回答格式错误时单列失败。超出适用范围返回 `None`，不计作正确拦截。
- 分开记录 `same_goals`、`instruction`、`parallel` 和 `place`。只有逐灯目标一致、确需立即操作、没有额外要求或前后依赖、地点成立时，`agreement` 才为真。用预先固定的期望计划核对两组数。正确计划中有多少得到保留、多少被误拦，错误计划中又有多少被拦下、多少被放过。正序和逆序逐条配对，同一句重复运行不增加独立样本数。
- 目录复核使用库内默认的顺序和地点判断。它只报告四项判断，未覆盖上面整包的全部复核。它不签发动作、不下发设备命令，也不能作为员工网页验收依据。

可选的 `audit_with_process(...)` 接受同样参数。原检查返回 `None` 时仍返回 `None`。若原检查未同意，保留意见并把 `process_compatible` 记为 `None`，不再提问。只有四项都同意时，才调用 `check_process(text, complete)`，独立判断只给出最终状态是否会漏掉中间变化。仅当原意见和过程判断都通过时，组合意见才成立。按每轮的原提议分别计数，不能把同一份过程答案复用两次报告成两次独立推理。

### 区分明确保留和没有提到

隔离复测时先固定 9B 规划器、房间目录和测试集，再构建两份本地复核程序。

```sh
python -B scripts/build_mentor_native.py --instruction-keep-review "$PRIVATE/instruction.pyz"
python -B scripts/build_mentor_native.py --mention-keep-review "$PRIVATE/mentions.pyz"
```

两份程序只在逐灯提问的措辞上有差别。候选版先列出原话涉及的全部设备，再给登记灯逐一填目标。“别动筒灯”明确提到了筒灯，应填“保持”。只有原话完全没说到的灯才填“未提及”。保留完整灯表，检查额外对象、重复名称和遗漏项。模型给出的逐灯目标不能单独决定执行。时机、地点、语气、顺序、其他要求和独立动作复核仍要通过。

比较时将旧题回放和未参与改写的新句式分开。每种新说法分别换两组灯名，记录首轮计划、独立复核和隔离验签结果。把需要等待、逐渐改变、先后操作或再调整第三台设备的句子单列，即使最终灯态碰巧相同也不能当作一次即时开关。两盏都要改的指令单独评估完整计划。

要检查验签以后的执行，在隔离进程中让员工插件连接模拟网关。成功时检查目标电源、其余灯态、四盏灯的亮度和色温，再恢复并复读初态。拒绝时核对零设备命令。为排障特选的样本只报告复现情况，不能估算日常成功率。实际办公室发令、网关确认和读回仍须另验。

### 区分临时改口和连续操作

“把台灯打开，口误，关上，壁灯别动”只需关台灯。“台灯开一下再关上，壁灯别动”要求经历一次开灯过程。两句的最终灯态可以相同，直接把原话改写成“关台灯”会抹掉差别。离线评测要分别检查被收回的话、仍然有效的动作、保持对象和时间条件。

将合成房间记录和原始 9B 完整评分交给 `home_base_correction_evidence.audit(record, trace, complete=...)`。它只研究同时点名两盏灯、没有亮度或色温等数值要求的请求。超出研究范围返回 `None`。程序从原话和房间重建问题并校验评分。原话、评分摘要或票数对不上时，不能继续使用这份证据。原有的配对评分工具 `home_base_correction_audit` 仍独立使用。

`ldm.mentor.pair_correction.questions` 提供三组独立问题。第一组要求本地老师引用改口依据并给出前后方向和不动的灯。第二组不提供登记表，让老师列出原话涉及的所有设备，避免把没登记的对象丢掉。第三组检查等待条件、真实的多次变化和附带任务。三组都看原话，互相看不到答案。可以并行采集后按题序交给 `assess`，也可在复查时用 `complete` 逐份取回已存结果。缺答、格式错误或超时都单列为未完成并保留在总数中。

`Comparison.matches` 表示三组证据和原始四项判断一致。四项包括要动的设备数、按提及顺序排列的两个目标及是否现在操作。逐轮记录从投票到房间计划和后续复核损失了哪些正确判断，并检查错误简化是否也通过。旧的两问对照由 `compare` 复现。两种诊断均不更改原计划、发放签名或请求设备操作。

#### 在隔离进程里检查改口有没有改变实际操作

用同一份 9B 房间规划和两份独立的本地复核程序做对照。两者都只给意见，不能发令。输出到研究目录，保留两份文件各自的摘要。

```sh
python -B scripts/build_mentor_native.py --mention-keep-review "$PRIVATE/mentions.pyz"
python -B scripts/build_mentor_native.py --correction-keep-review "$PRIVATE/corrections.pyz"
```

第二份程序先判断说话人是否真的收回了一种开关方向。普通请求沿用原来的复核问题。这次分类耗时也要计入总时间。若明确改口，另从原话独立提取所有设备，检查时间条件、实际步骤和附加任务。只给动作数量和操作范围两道问题增加改口、分步、取消等对照例子。各题都不看初始灯态、房间计划和其他题的答案。改口依据必须出现在原话中，动作对象、开关方向和要保持的灯必须与独立复核一致。任一检查不通过都不能改走另一份程序重试。

对照时先冻结两版都要测试的原话和模拟初态。对有误操作风险的样本，把模拟灯设到与错误提议相反的状态，避免把“本来就到位”误算成拦截成功。分别记录复核分歧、采样过期、是否发出模拟命令，以及恢复后所有灯的完整状态。初次采样超过 5 秒不能继续，二次采样和验签仍使用原时限。隔离验签、员工插件配模拟网关和实物验收分别统计。

#### 让独立语言检查与取数同时进行

`python -B scripts/build_mentor_native.py --overlap-correction-keep-review "$PRIVATE/concurrent.pyz"` 生成单独的双帧测试程序。它只和 `keep_overlap.after_plan` 配合使用。原单帧程序的入口不变。不要把两个程序串起来重试同一句话。

1. 在规划主机上校验首份计划后，只对明确写一盏、保持另一盏的候选启动语言检查。第一帧仅含协议名、请求编号和原话。复核程序不能看到首份计划、灯态或用户身份。
2. 先提交改口分类，其他独立的角色、地点和委托检查可以同时开始。只有范围题和开关题需要等分类结果来决定问法。若明确改口，还要单独检查设备清单、时序和附加任务。每项在本轮只问一次。
3. 等员工插件取得本次读数后，第二帧把原编号和完整请求送回同一进程。核对两帧、原话和读数，再返回有绑定的意见。没有匹配的第二帧就没有可用的结论。放弃请求会结束并清理这一轮的工作，下一轮不能取用。
4. 计时分开记录从第一帧开始的总复核耗时、插件发出第二帧后还要等待多久，以及第二次取数到验签结束的时间。前两项有重叠，不能相加。初次采样有效期和写入前的复查要求保持不变。

#### 对普通请求单独调整保持和委托的问法

用相同的目录、同一句原话、相同的模拟初态和两份独立构建的程序做对照。两者都使用上面的双帧协议。每次只运行其中一份，不能用第二个结果替代第一个结果。

```sh
python -B scripts/build_mentor_native.py --overlap-correction-keep-review "$PRIVATE/reference.pyz"
python -B scripts/build_mentor_native.py --ordinary-keep-review "$PRIVATE/ordinary.pyz"
```

- 第一题仍由老师根据原话判断有没有改口。只有回答“普通或不明”才在逐灯角色、委托目的和话语用途三道题后附加说明。它们分别核对不干预和要求熄灭、目标状态和当前状态、短口令和引用。这个分类不代表允许执行。没有由程序检测关键词或标点来选方向。
- 明确改口、分步、撤回、超出范围等分类沿用对照版的问题。保留完整的原话、独立代号复核、单灯开关判断、设备清单、时机及绑定检查。老师答复失败或帧校验出错时单列异常，不能记成语义上正确地拒绝了一次操作。
- 先在两份程序中按相反顺序轮换测试。逐条统计新通过、新失败、错误提议和误操作，单列原有复现组和新收集的表达。比较速度时只比较两版都完成的同一组操作，另外统计未执行请求的耗时。最后接回员工插件、整屋规划和模拟网关，核对设备改变、同一消息重复提交和恢复，不能从复核意见直接推断执行结果。

#### 在同一台机器比较串行与并行复核

`scripts/home_base_review_channel.py` 为一次完整房间请求提供两个回调。每轮单独进入上下文，传入同一份模型版本摘要、目录摘要和用户原话。调用方管理本地进程、通信时限和身份校验。

```python
from home_base_review_channel import coordinate

with coordinate(
    text, kit_pin, catalog_pin,
    planner=room_exchange, post=send_start, exchange=finish_and_read,
) as (plan, review):
    result = exercise(
        **fixture, text=text, kit_pin=kit_pin, catalog_pin=catalog_pin,
        planner=plan, reviewer=review, room_options=True, intent_first=True,
    )
```

这里的 `exercise` 来自 `tests/office_keep_resident_native.py`。测试中只连接模拟网关。串行对照使用相同的 `exercise`，直接传入原规划回调和单帧复核回调。交替安排每条指令的先后次序，记录同一进程内的耗时。两组都要记录从调用员工插件到返回结果的时间，恢复和额外的独立评分另计。

- 首次规划只看原话和已固定的目录。校验请求、版本和回复绑定后，符合条件的计划才会启动复核。插件读取模拟房间，复核意见必须绑定这次读数。
- 复核不一致时不开放第二次规划。流程在中途停止时丢弃这轮待处理的请求。任何一次请求编号都不能复用，关闭后的回调也不能再用。
- 复核一致时仍须重新读取状态，按原流程检查两份计划、时间、权限和回执。若流程已停止，仅为比较模型稳定性而另做的评分不能计为执行前的复核。
- 完成一次操作必须看到模拟网关确认、目标灯读回正确、其余灯无变化，并在恢复后逐项对照初态。没有操作的请求必须没有写入且前后状态一致。单机耗时不含浏览器、办公室局域网和真实硬件。

### 从一次 9B 前向计算分辨现在动手与保持现状

这里只诊断语气和时序。正例是明确委托现在改变设备，反例包括状态汇报、引用、询问、取消、待满足条件和延后执行。分数不能生成设备动作、授予执行权或创建预约。

- 原系统对照用原用途分类的 `operate`。另用冻结的整屋 9B 适配器，输入用户原话和固定二选一问题。两者的适配器和问法都有差别，不能把全部差距归因于取了哪一层。分离这一因素时，在同一次前向计算中对比末层选择位置和多层结果。
- 按表达方式留出整组测试题。更换灯名、去掉标点后相同的模板不能跨训练集和留出集。只交换语序的题目另算两次结论不一致的对数。每对训练行一正一负，方向可以交换。训练行号、标签和设备读数都不进入问题。
- 在模型和评分头均处于评估模式时调用 `home_base_speech_vote.question`。以 `home_base_speech_layers.observe(model, head, tokenizer, rows)` 包住一次原有的 `score_option_rows`，每批最多四行。先按实际输入标记核对原文范围，分别读取第 16 层、第 24 层和最终层的选择位置、原话末标记以及原话各标记单位向量的均值。截断、重复前向或行号错位都拒绝计分。

```python
import home_base_speech_layers as layers

# 仅在隔离实验中使用。train 和 test 各自保持原来固定的行顺序。
models = layers.fit(train, train_labels, kit=kit_sha256)
scores = layers.margins(models, test, kit=kit_sha256)
```

特征形状为 `[行数, 3, 3, 隐藏宽度]`，保留在私有目录。单线程、低优先级拟合九个配对线性分类器，不更新 9B。先在层内取三项分数的中位数，再跨层取中位数。严格大于零才算即时请求。分开统计漏判、误判为即时、修正和新引入的错误。联合对照按同一原话匹配 30B 的语气和时序结果，三者必须同时同意。不要把三项同意记作完整计划正确，也不要把成组的换名题当成独立用户。实际控制仍需单独验收目标、保护项、下发、读回和恢复。

#### 单独判断一句话能否作为一步灯光操作

这个实验只判断原话是否要求现在一次完成灯光调整。一句话可以同时指定两盏灯，也可以要求保留另一盏灯的原状态。问法示例、转述、叫停、延时、分步操作、其他房间和额外非灯设备都不适合直接按当前房间的一步灯光计划执行。否决后仍需另行决定该回答、追问还是交给其他流程。

沿用上面三层九组特征，冻结 9B 和原计划模型。在划分训练和留出集时先按语义分组，再用 `check_split` 检查重复原话和仅改灯名、数字或标点的模板。检查只发生在训练端，逐句推理接收原话。先独立保存 `training_pin` 的结果，每一对相邻样本正负各一条。提取特征时同步记录每行原话经 `home_base_prepare.encoded` 编码后的 SHA-256。

```python
import home_base_light_intent as light

assert light.training_pin(rows, labels) == training_sha256
weights = light.fit(
    features, rows, labels, kit=kit_sha256, training=training_sha256,
    held=held_texts, names=all_lamp_names, observed=observed_text_digests,
)
```

将返回的权重写入私有文件并单独固定摘要。下面的整屋研究服务需要同时提供 `reviews`、`review_pin` 和 `lighting_training=training_sha256`，客户端用 `home_base_speech_wire.lighting_key(kit, catalog, readouts, reviews, training)` 绑定五项摘要。普通语气判断与灯光判断的权重和请求不能混用。

评估时对同一句原话分开请求整屋计划和灯光判断。两者共用已加载的 9B，灯光判断另做一次前向计算。比较增加否决条件前后的完整计划，逐项核对目标、动作、数值、没有重复动作以及要求保持原状的设备。把漏掉的正确计划、错误的目标或动作、不该立即操作却提出写入分开计数。语言判断本身不能授予控制权限。这里不接设备。

#### 区分口误和必须经过的中间状态

把两类原话成对放入专项训练。一类要求只做更正后的单灯开关，另一类仍明确要看到两个状态。保留另一盏灯不动。按说法整组留出，交换灯具和方向。专项训练、一般灯光训练和两份测试集各自固定摘要，先检查跨组重复。专项训练没有覆盖两盏都动和调光。

在隔离研究进程中分别用 `Intent.load` 加载两份权重，指定同一个基座包和不同的训练摘要。一次语言前向计算同时读取两项意见。整屋规划另行计算，不能将两项意见当成两个独立模型相互验证。

```python
general_vote, order_vote = light.compare_order(
    engine, head, score, text, general=lighting_readout, order=order_readout,
)
```

先逐条验证规划回执与原请求的绑定，再用相同原话的摘要对齐两个布尔值。用 `light.shadow_counts` 分别统计全部建议、完整匹配项和错误项。每行依次为原话、已验证的整屋回执、一般灯光判断、顺序判断。四列口径如下。

| 列 | 计入的写入建议 |
| --- | --- |
| `original` | 整屋规划提出的全部写入 |
| `general` | 一般灯光判断也同意 |
| `unrestricted_order` | 每条建议都要求两项判断同意 |
| `scoped_order` | 一般灯光判断同意，且仅在原有双灯复核范围内额外要求顺序判断同意 |

最后一列复用 `keep_overlap` 的范围判定。原话点名两盏已登记灯，计划只开关其中一盏并明确保留另一盏，且没有整组动作。判断依据是计划类型和设备范围，不根据特定措辞替模型选动作。此处只输出计数。没有写入的对照还需另测能否按要求分步、追问或转交。

#### 离线比较改口与有序的两步操作

`scripts/home_base_lamp_sequence.py` 只研究一句话中提到两盏已登记的灯、其中一盏应保持不动的情况。保留操作顺序，才能区分“开了再关”和“直接关”。当前 `home.plan.v1` 每个目标只有一份最终要求，不能承载同一盏灯的两次操作。这里的 `Draft` 只供离线比对，没有写入接口，也不能取最后一步交给现有执行器。

| 类别 | 比对要求 |
| --- | --- |
| `single` | 目标灯、保持不动的灯和一个电源状态都吻合 |
| `ordered` | 两个灯名的角色吻合，且两次电源状态顺序正确 |
| `uncertain` | 还没有决定要不要保留中间步骤，不提出动作 |
| `withdrawn` | 要求已撤回，不提出动作 |
| `other` | 可选的范围外类别。查询、预约、调光、两灯都动等留给各自的处理流程，不产生单灯方案 |

按整组说法划分训练和测试，换灯名、换方向的变体留在同组。先固定示例、测试原话和模型包摘要，再用 `home_base_speech_vote.question` 按原话采集特征。每句共用一次 9B 前向计算的三层、每层三个位置。训练标签、预期顺序和另一种判断的答案均不进入该次计算。拟合在隔离进程中使用单个 CPU 线程。

```python
import home_base_lamp_sequence as seq
from home_base_prepare import encoded, sha

pin = seq.training_pin(room, examples, kit)
study = seq.fit(
    room, examples, train_features, observed=train_observation_hashes,
    held=test_texts, kit=kit, training=pin, direction_penalty=1.0,
)
results = study.predict(
    room, test_texts, test_features, kit=kit,
    observed=[sha(encoded(t)) for t in test_texts],
)
```

`examples` 每项为原话和 `Draft`。特征形状为 `[句数, 3, 3, 隐层宽度]`。训练特征可按原话摘要重排，测试特征须已按输入顺序排列。采集时另行核对特征文件、原话清单和模型包的摘要。每类都需要训练样本，包含 `other` 示例时才扩展分类。拟合使用类别平衡的岭回归。对每个类别先取每层三个位置的中位数，再取三层中位数。`direction_penalty=0.01` 只用于对照两组方向判断，其他部分的正则强度保持 1。

- `joint` 直接从十种完整草案中选择。范围外示例增加第十一类。
- `factored` 分别判断请求类别、目标在原话里先出现还是后出现，以及单步方向或两步顺序，再组装草案。
- `agreed` 仅在两份草案完全相等时返回结果。两者共享特征和训练样本，仍可能一起选错。

按一步和两步分别统计完整匹配、误加步骤、漏掉中间步骤、目标互换、同目标反向。对照组只标注“不能直接操作”时，只统计错误提出立即一步的数量，不能推断唯一的正确回复。旧版没有范围外类别，因此不能只比较混合总分。所有比较均不授予执行权限。

#### 把三层判断接到模拟员工请求

一次试验只更换双灯复核中的“是否要求立即操作”这一项。第一份整屋计划、30B 的独立判断、二次采样和计划复查保持原流程。独立评审只看原话，收不到第一份计划。三层特征来自一次额外的 9B 前向计算，与首份计划共用已加载的模型，不复用首份计划的答案。

在 Linux 的隔离评测进程中使用上面的整屋模型包和四灯合成目录。核对目录、包和读出权重的独立 SHA-256。读出文件用 safetensors 保存，元数据包含 `kit` 和 `version`，分别为整屋包摘要和 `home_base_speech_layers.VERSION`。每个层和位置保存双精度的 `center`、`weight`、`intercept`。不要改动包内固定摘要的加载器。仅把所有者可访问的套接字目录同时交给模型进程和同一用户的实验进程。

```python
# 模型进程，先设置单线程、低优先级和资源上限。
import home_base_speech_runtime as runtime

runtime.serve(
    directory, model, bundle, kit_pin, catalog, catalog_pin, weights, weights_pin,
    seconds=920, requests=240,
)
```

在用 `--contrast-keep-review` 构建的独立复核包中导入 `mentor.keep_review`。待服务就绪后，把下面两个回调交给 `exercise`。一次只处理一条模拟请求。评审、模型和驱动之间只使用受控的私有通信，员工网页不能指定回调。

```python
import home_base_room_service as room
import home_base_speech_wire as speech
from mentor import keep_review

pin = speech.key(kit_pin, catalog_pin, weights_pin)
path = directory / (pin[:24] + ".sock")

def room_pipe(packet):
    return room.unpack(packet, speech.wire.exchange(path, packet))

def review_pipe(request):
    def check(text):
        query = speech.packet(text, pin)
        return speech.checked(query, speech.wire.exchange(path, query), pin)

    return keep_review.study_speech(request, speech_check=check)
```

每条请求使用新的编号。未触发第二次规划时，另发一份新编号的相同原话检查稳定性，排除在该条请求的耗时之外。复核不通过时不能把第二次规划变成重试。分别统计错误写入建议、拦截、实际发包、已到位、完整通过和新出现的漏判。用 `home_base_keep_outcome.grade` 核对冻结的预期。保留模拟网关完整的恢复检查。前后两批在不同时段运行时，分列模型服务内耗时和跨机等待，不能把总耗时差都归因于推理。

#### 在完整房间中复测同一用途判断

若整屋规划使用 `home_base_reviewed_room`，保留该包的设备目录、复核组件和原始模型。额外传入已校验的复核目录与摘要。两项必须同时提供。读出文件仍绑定训练时的父包。服务加载复核组件前后都核对父包，任何一项不符都终止试验。

```python
# 隔离模型进程，n 是已冻结的情境数。
runtime.serve(
    directory, model, bundle, kit_pin, catalog, catalog_pin, weights, weights_pin,
    seconds=450, requests=3 * n, reviews=reviews, review_pin=review_pin,
)

# 评测进程，沿用上面的 room_pipe 与 review_pipe。
pin = speech.reviewed_key(kit_pin, catalog_pin, weights_pin, review_pin)
path = directory / (pin[:24] + ".sock")
packet = room.packet(
    review_pin, catalog_pin, text, registered_names=True, lamp_sets=True, room_options=True
)
```

这里有三种不同的绑定。整屋请求使用复核包摘要，语气读出使用父包摘要，私有套接字和用途问题共同绑定父包、目录、读出和复核包。语气题只接收这一轮的原话。对外的网页与设备执行程序不加载这个实验入口。

每个情境预留两次规划和一次用途判断。记录本轮是否真的走到复核。若没有触发用途判断，在本轮结束后用新编号单独测一次，并标为诊断。未触发的第二次规划也在计时结束后单独测。两项诊断只统计模型表现，不参与原决定、签名或重试。对照时检查原话、设备初态及首份计划是否相同，并逐条记录新增通过和回退。设备已符合目标时无需签发写入回执。

#### 把有序草案用作模拟员工请求的否决条件

这个入口默认关闭。它仅在隔离进程中检查原规划已经提出的单灯电源操作，要求同一份计划明确保持另一盏灯不变。原有房间规划、地点复核、用途判断、成组动作和设备执行权限均保留。复核不会补动作、拆解步骤或启动预约。

1. 使用上节包含范围外示例的五类训练集和 `direction_penalty=1.0`。另存模型包、训练集和权重文件的 SHA-256。文件只含五组读出参数，按完整草案、类型、目标、单步方向、两步方向排列。每组有九个视图，每个视图依次是中心、权重和偏置。保存为私有 safetensors 文件，禁止写进项目目录。
2. 在整屋试验进程同时提供 `lighting_training`、`reviews`、`review_pin`、`sequence_weights`、`sequence_digest` 和 `sequence_training`。缺失某项、摘要不一致、类别数不符、存在多余或无效张量时终止启动。文件摘要由调用方另行核实。
3. 通过独立的 `sequence_key` 找到套接字。沿用整屋请求格式，仍以复核包摘要和目录摘要生成请求。只在模拟驱动内注册此地址。一般用途题仍可单独调用，它的答复不替代有序草案复核。

```python
from safetensors.torch import save_file
import home_base_lamp_sequence as seq
import home_base_speech_wire as speech

params = {
    f"{i}_{j}_{k}": tensor.clone().contiguous()
    for i, block in enumerate(study.models)
    for j, triple in enumerate(block)
    for k, tensor in enumerate(triple)
}
save_file(params, str(sequence_weights), metadata={
    "kit": study.kit, "training": study.training,
    "version": seq.VERSION, "direction_penalty": str(study.direction_penalty),
})
pin = speech.sequence_key(
    kit_pin, catalog_pin, lighting_digest, review_pin, lighting_training,
    sequence_digest, sequence_training,
)
path = directory / (pin[:24] + ".sock")
```

规划器先按登记名检查目标，随后用同一个 9B 对原话单独计算一次。复核问题看不到首份答案和现场状态。房间目录要能唯一对上两盏灯。只有两种读出都与原计划的目标、开关方向和保留对象完全一致才保留建议。遇到其他登记对象、漏步、撤回、未决或冲突时，这条单灯建议停止。原来就停下的结果仍然停下。调光、多灯同时变化和全屋计划沿用原来的流程。

两次规划都要经过同一复核，绑定中包含该试验版本和原规划摘要。独立复核进程检查读数的时效和请求绑定，负责语言复核的老师看不到首轮计划或设备状态。独立意见不一致时不进入签名。未进入第二次规划时，驱动只为测量稳定性另发一条规划请求，单列为诊断。不能将诊断结果用于执行。按原有 `exercise` 约定核对模拟签名、网关确认、四灯各项读回、重复提交和恢复，按前述 `grade` 区分计划正确和成功改变状态。

#### 换灯名后，顺序复核还能否选对设备

`scripts/home_base_sequence_names.py` 提供两种分开的离线实验。两者都沿用原有的完整计划核对。只有整句和分项两种判断都同意原先的单步建议，建议才会保留。实验代码没有网关、调度或签名入口。

**只在复核时用代号。** 先固定整轮实验用的名称对。整屋模型继续看原文。复核模型按首次提及的顺序给两盏灯分配代号，同一盏灯再次出现时沿用第一次的代号。仅替换完整的登记名，保留其余文字。生成的代号必须恰好覆盖替换的位置，换回时须逐字得到原句。冲突、意外多出的代号或无效返回都使本次试验失败。不得换一组名称重试后挑选答案。

```python
import home_base_sequence_names as names

# 分别运行两个固定的实验，比较同一批输入和原名对照。
short_review = names.wrap(propose, classify_text, sequence_pin, aliases=names.SHORT)
number_review = names.wrap(propose, classify_text, sequence_pin, aliases=names.NUMBERED)
```

**只在训练时换名。** 在已划分的合成训练集中，预先独立选出替换名。使用 `training_example(room, text, draft, replacements)` 同步转换原话和草案。它检查两盏灯的提及次序、主次、操作次数和方向。没有目标的撤回、未决和范围外样本仍不带目标。将原例及其换名版本放在同一个训练分区，按包含新旧名字的目录重新计算训练摘要，核对去名、去标点和数字归一后的重复。复用冻结的 9B，另拟合顺序判断参数。推理时完整保留原话和登记名。

**两种复核同时生效。** 另用 `names.paired(propose, original, renamed, original_pin=first, renamed_pin=second, aliases=names.NUMBERED)` 对照。先由换名训练后的参数复核原话，只有仍然保留原建议时，才让原有参数看编号代号。两个参数包各自使用上面的 `sequence_key` 绑定，前后两道复核只能否决。原始提议不完整时，两道复核都不能补写动作。离线回放中分别核对进入每层的次数，不把复用存档计算的时间计为重新推理耗时。

用同一批已提取的特征比较新旧参数。逐项报告完整草案正确数、两种判断均误给一步建议的次数、补回和丢失的正确判断，以及同一句话换全部名称后都正确的组数。只有“不可一步执行”标注的旧例只统计有没有误给一步建议。测量初次规划时还要分别统计复核前就已停止的请求。离线对照不改变现有房间服务。

#### 用户撤回一部分动作时，分开测保留顺序和方向

`scripts/home_base_lamp_events.py` 用第一次顺序复核已有的九组 9B 特征做离线对照。模型分别判断原话要求保留哪些步骤、单步指令的方向、两次相反操作中先提到的方向。它没有选灯、执行、预约或更改原建议的接口。若用户要求依次执行两步，单步建议必须停止。没有获得可执行计划的请求仍要计入漏答。

训练前按句式分组，调换开关方向、保留第一步、保留第二步、保留全部、撤回全部这些变体要留在同一分区。设备名和标点归一化查重只能排除重复，不能替代人工划分语义组。训练标签 `Reading(role, first)` 的 `first` 记录最先提到的方向。只在两步相反且用户保留后一步时，才用相反方向做比对。单步用 `direct`，其他用途用 `Reading("other", None)`。

```python
import home_base_lamp_events as events

digest = events.training_pin(room, examples, kit)
study = events.fit(
    room, examples, features, kit=kit, training=digest, observed=train_ids, held=test_texts
)
readings = study.predict(room, test_texts, test_features, kit=kit, observed=test_ids)
comparisons = [
    events.veto(raw, reading)
    for raw, reading in zip(original_comparisons, readings, strict=True)
]
```

`train_ids` 和 `test_ids` 都按特征行的原始顺序取 `sha(encoded(text))`。另行核对完整输入文件、模型、特征、原判断及顺序。运行时单线程、低优先级，并限制资源。复核前保存两份原始意见，避免把否决后的未决状态误报为模型的原始判断。

分别核对最初选项还原的计划、房间规划结果、原有顺序复核后的结果。最后只计算加入新判断可能产生的变化。将错误建议变为停止与把指令做对分开计数。同步报告被误拦的正确计划。当前对照没有接入现场服务。

### 单独续训双灯开关方向复核模型

一句话里先开后改成关、先否定关再要求开，可能提到完全相同的两盏灯。先检查整屋 9B 提出的设备、方向和保留项，再看哪一项复核意见使计划停下。只有原计划正确、方向复核提出相反意见的情形，才可能单靠这项修改修好。整句选错数量、把说明当命令等问题要分别统计。

1. 用 `home_base_final_effects.encode(room, text)` 构造输入。编码按首次出现的顺序标记两盏灯，再次提及同一盏灯沿用原标记。操作类别也要按提及顺序编码。把每组相近说法及其改写放在同一分区，再用 `home_base_effects_continue.pattern` 去掉标点和空白查重。保留评估集，训练接口只接收旧训练集与新增训练集。
2. 从已校验的离线模型包取出父模型，在限制时间、内存及单个 CPU 线程的低优先级进程中运行。三次对照均从同一个父模型独立开始。每批有放回抽取 32 条旧题和 32 条新题。旧题只在对应输出与标签一致时保留父模型的分布约束。新题随机遮盖 8% 的普通字符，设备标记保持不变。

```python
from home_base_effects_continue import continue_fit, pattern

seen = {pattern(row) for row, _ in replay + additions}
if seen.intersection(pattern(row) for row, _ in held):
    raise ValueError("evaluation_overlap")
candidate = continue_fit(
    parent, replay, additions, seed=80019, steps=560, size=64, seconds=90
)
```

3. 在独立副本中只替换 `power`，重新封装并载入，核对父包未变、其他张量逐个相等。使用 `home_base_room_trial.build` 分别构建两组复核。对每句原话只取一次整屋模型评分。用同一份包含问题摘要的完整记录在两组中重放，先验证父版计划能逐条复现，再比较改正、回退和新增错误写入建议。
4. 方向判断的“其他”也包含不确定和三个输出不一致。分开检查正反方向、保留项、询问、条件、引用与撤销。方向判断正确、完整计划正确、模拟执行通过、实物动作得到确认是四种证据。新增错误写入建议必须单列，不能用总分提高抵消。这里的代码没有部署、发令或创建预约的入口。

#### 只在两份意见都明确保留同一盏灯时比较方向

直接更换方向复核模型会同时改变两盏灯都要动的请求。还有一种容易漏掉的变化，旧模型明确提出反方向意见，新模型无法判断，于是这一项否决就消失了。用 `home_base_direction_specialist` 单独对照这两种现象。它只为离线重放选择一份复核模型，不能看到 9B 提案，也不能决定是否执行。

- 先校验两个离线包的来源和张量差异。仅允许 `power` 不同。两份模型使用同一条原话、同一房间和同一份提及顺序，各自使用自己的词表。先冻结所有输入和预期结果。
- 两版各自都需要联合判断以及两个逐灯判断一致，且三个分数各自严格高于 0.9。只有两版明确指向同一盏要变的灯、同一盏要保持的灯，并且方向相反，才选用专项版。其余情况选择原版。数值代表分类分数，不能充当授权。此实验也不采用三个相近模型投票来推断正确率。
- 选择之后仍走完整房间计划流程。复用同一份 9B 分数，保留原有的作用范围、否决和撤回检查。先校验原版回执，再对照直接替换与限定范围两种结果。对两灯都变、保持其一、整句撤销、询问、条件及引用分别计数。同一句交换设备身份后，两次都对才记作一组通过。

```python
from home_base_direction_specialist import Arm, select
from home_base_final_effects import encode, numbers

row = encode(room, text)  # 已验证输入只点名两盏不同的灯
votes = [numbers.predict(model, [row])[0] for model in (original, specialist)]
choice = select(*votes)
review = specialist_trial if choice is Arm.SPECIALIST else original_trial
result = review(record, trace=frozen_trace)
```

当 9B 的整句路由明确为停止，另一个问题却判断为要求立即操作时，原来的单项恢复逻辑需要复核保留项。只有两个端点都被提及、作用范围已选出一个、该端点有可用动作，且另一端点实际投给了“保持”，才能继续尝试恢复。仅在候选项里提供“保持”不能作为证据。整句路由最高分并列也不能恢复。已经选了单项路由但返回多项动作的情形沿用原有改口检查。用冻结的原始分数重放时，分别报告写入建议变为停止、正确操作被拦下、仅停止原因改变三类结果。停止可以避免发错命令，但不能算作完成用户要求的操作。

### 区分方位参照和未登记的操作对象

先把“门帘旁的灯”和“先打开门帘，再调门帘旁的灯”分成两种请求。前者用门帘指明位置，后者还要求操作门帘。即使两次出现的名称一样，训练时也要按原文字符位置分别标注。漏掉前一项时不能只执行后一项。使用合成配对时，保持两盏已登记灯的身份和提及顺序一致，变更附加要求的位置、名词、开关方向和改口措辞。对照集按编码后的文本去重。

`home_base_landmark_review` 只用于离线对照。先用同一训练凭据校验两份复核包的来源、完整摘要和张量清单，确保只有 `omission` 一组发生变化。若另有方向选择，先为相同方向准备两份包。运行过程中不使用标签来决定选哪个模型。

- 只比较恰好各提到一次的两盏不同灯。其余设备、单灯或重复提及沿用原版。
- 若原版认为遗漏了设备，专项模型必须在原有标记的每个字上都给出至少 0.90 的背景分数，全句没有新标记。三份位置模型还必须分别对两处灯名和整句都判断为本房间。任一位置模型认为跨房间、明确排除或无法确定时，仍选原版。
- 原版没有标记时，若专项模型在已登记名称以外给出大于 0.98 的额外设备分数，可以选专项版补查。一次高分只能改变离线复核分支，不能授权或生成操作。数值是实验设置，不表示在真实家庭场景的正确率。
- 使用选定的整份复核包重放同一次 9B 评分，包含原有的作用范围、地点、操作方向和撤回检查。分别统计名称位置是否命中、整份计划是否准确、是否新增错误操作建议。漏报额外设备和正确停止要分开计数，其他环节也可能让请求停下。

```python
from home_base_landmark_review import Arm, build

choose = build(original_omission, landmark_omission, paired_location_models)
arm = choose(room, record["text"])
review = landmark_trial if arm is Arm.LANDMARK else original_trial
result = review(record, trace=frozen_trace)
```

两类对照均需留出新样本。一类让同一个物体先作为操作对象再作为方位参照，另一类改变明确要保留的灯所在的房间。对本地指令，在模拟网关遍历两盏灯的四种初态，要求全程保留指定对象且每次恢复。原来恰好处在目标状态不能抵消计划缺失。上述检查不接入在用的助手。

### 改口、保留与整句撤销的离线对照

在同一房间依次提到两盏灯时，应分别检查两件事。第一，最后还需要操作哪一盏。第二，这盏灯最后应该开还是关。比如“落地灯起初想关，最后还是打开，台灯照旧”，即使正确选中落地灯，也可能把早先的“关”当作最终要求。整句话又被撤销时，两盏都不能动。

`home_base_scope_specialist` 只选择离线复核方案。每个输入包由 safetensors 内容和预先保存的摘要组成，必须符合相同的训练记录。用相同房间、顺序、原话和一次 9B 评分重放两组方案，不向设备发令。

1. 预先固定地点和方向复核模型。在此基础上准备原包及仅改动两份灯光范围模型的副本。跨包核对独立性，保留共用的第三份范围模型。
2. 只研究两盏不同的灯各点名一次，9B 选择当前执行、明确一盏开或关、另一盏保留的情况。含数值或比例的请求沿用原流程。通过原始问题和完整分数重建草案，拒绝错配的评分。
3. 原三份范围复核把整句判为取消时，只有两份新复核分别以大于 0.90 的分数选中草案指定的同一盏灯，才继续检查开关方向。仅检查范围的 `scope_only=True` 用来对照误判，不能据此接受方案。
4. 方向复核必须同时认同两盏灯的最终要求。默认使用原包的方向模型。可另备一份相对原包只改变 `power` 的对照包，专门判断是否选用新的范围模型。它不能替换输出动作。选定方案后，完整复核仍可停止。

```python
from home_base_scope_specialist import Arm, build

choose = build(original_pair, scope_pair, training, contrast_power=direction_pair)
review = scope_trial if choose(record, frozen_trace) is Arm.SPECIALIST else original_trial
result = review(record, trace=frozen_trace)
```

除整份计划外，按组检查两条方向相反的指令、整句取消和越出房间或清单的指令。每条本地指令用两盏灯的四种初态独立模拟，分别统计目标已满足、确实发生改变、错误计划、保留对象变化和恢复结果。被拦住的方案即便碰巧已到目标也不能算作答对。重新用于排障的题另列，不能与下一批未看过的测试题合并报告。

### 为已有房间包加装双灯复核更新

`home_base_room_update.py` 给已通过计数检查的房间包增加一份可选权重。保留原 9B、适配器和房间目录。仅在用户点名两盏不同的灯且没有提取到数值候选时，才检查是否使用新版方向、位置和范围判断。灯组投影沿用原来的组内核对。单灯、调光、其他设备等请求仍走原复核。模型的第一批分数只计算一次。遇到明确时间限制时仍执行上文的时间检查。

准备原房间包和五份完整的复核权重文件。每份都须从同一份原始 `review.safetensors` 单独派生。位置文件只改三份 `paired_place`，方向文件和方向交叉核对文件分别只改 `power`，方位参照文件只改 `omission`，范围文件只改 `scope_1` 和 `scope_2`。最后一份方向权重只参与核对。保留每份来源独立核实过的 SHA-256。所有文件放在仓库外。

```bash
umask 077
export PYTHONPATH=src:scripts
UPDATE="$PRIVATE/pair-update.safetensors"
python -B scripts/home_base_room_update.py seal \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --digest "$ROOM_PIN" --update "$UPDATE" \
  --locations "$LOCATIONS" "$LOCATIONS_SHA" --direction "$DIRECTION" "$DIRECTION_SHA" \
  --landmark "$LANDMARK" "$LANDMARK_SHA" --scope "$SCOPE" "$SCOPE_SHA" \
  --verifier "$VERIFIER" "$VERIFIER_SHA"
```

输出路径必须在模型目录与原包目录之外，且不能已存在。核对输出的 `parent` 与原包摘要一致，将返回的 `digest` 作为 `UPDATE_PIN` 独立保存。更新文件内只保留变动的复核权重和绑定信息。它绑定原包、原复核文件及配套运行代码。接收端先单独验证，再启动新的预览进程。

```bash
python -B scripts/home_base_room_update.py verify \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --digest "$UPDATE_PIN" --update "$UPDATE"
python -B scripts/home_base_room_service.py serve \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --review-update "$UPDATE" --digest "$UPDATE_PIN" \
  --catalog "$CATALOG" --catalog-sha256 "$CATALOG_PIN" --directory "$SESSION_DIR" \
  --registered-names --lamp-sets --room-options --seconds 900 --requests 100
```

`ask` 和 `pipe` 使用同一组会话参数和 `--digest "$UPDATE_PIN"`。只有服务端读取更新文件。按下节构建 MossWork 预览程序时也要把 `--office-room-preview` 的参数换成更新摘要，并使用该程序导出的模拟目录。回退时停用新进程，用原包摘要启动原服务，去掉 `--review-update`，同时切回原预览程序。不要混用两个会话。更新不增加执行、调度或外发能力。

### 分开核对方向改口与整项撤销

`scripts/home_base_direction_consensus.py` 只做离线对照。使用同一份已核实的 9B 评分，再调用 `use_contrast(room, text, trace, original, specialist, contrast, scope_changed=...)`。后三份分数分别来自原方向模型、单灯改口模型和后续训练的方向核对模型，必须使用同一原句和相同的设备提及顺序。返回值只表示在这一次对照中是否选择第三份复核模型。上节的更新包没有启用这项实验。

- 不同时改变范围复核和方向复核。两个设备须为不同的点名灯，无数值候选。原方向模型和后续模型要各自通过原有置信门槛，且只在同一个目标的开关方向上意见相反。
- 单灯改口模型未得到完整结论时，检查它对整组、第一盏和第二盏灯的三个最高分选项。三个选项都须唯一，并与后续模型的完整结论一致。
- 9B 的原始答卷须明确选中现在只动一盏，且清楚指定另一盏保持不变。单项停下不能解释为要求保留。给定相同保留对象，9B 希望开灯还是关灯不影响选择哪一份复核模型。
- 用所选模型重做整套复核。不得拿方向票填补缺失动作或改写原计划。逐笔比较误放、误拦、计划和模拟恢复。单独报告已用于定位问题的原句与后来留出的请求。

### 在 MossWork 的「住宅方案试用」预览整屋计划

为隔离试用环境单独构建宿主程序，沿用原来的 `mentor-office-preview` 插件。新开关只改变合成试用请求的处理方式。既有员工、对话、定时任务隔离、模型双凭据核验和非试用请求的入口保持原样。默认构建不启用整屋试用。没有安装插件或已认证的模型宿主时，单独运行下列命令不会发布网页。

```bash
umask 077
mkdir -m 700 "$PRIVATE/preview"
python -B scripts/build_mentor_native.py "$PRIVATE/room.pyz" --office-room-preview "$ROOM_PIN"
python -I -S -B "$PRIVATE/room.pyz" --catalog > "$PRIVATE/preview/catalog.json"
CATALOG_PIN=$(sha256sum "$PRIVATE/preview/catalog.json" | cut -d' ' -f1)
PYTHONPATH=src:scripts python -B scripts/home_base_room_service.py serve \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --digest "$ROOM_PIN" \
  --catalog "$PRIVATE/preview/catalog.json" --catalog-sha256 "$CATALOG_PIN" \
  --directory "$PRIVATE/preview" --registered-names --lamp-sets --room-options --seconds 900 --requests 100
```

服务输出 `ready` 后，已认证的试用宿主可在相同 Linux 用户下以 `python -I -S -B "$PRIVATE/room.pyz" --directory "$PRIVATE/preview"` 启动标准输入输出工作进程。目录必须是绝对路径，由当前用户独占。目录路径和模型摘要由宿主提供。请求中只能传入试用协议、随机编号、试用标志和原话。不要把标准输入输出直接暴露给浏览器。

本版整屋试用程序要求服务端同时启用以上三个选项。`--room-options` 细化单独点名灯组、登记场景或传感器时的选项说明，并启用[灯名共同后缀的候选分组](#所有灯带应该包含哪些灯)。保留原话、选项顺序、动作编号和独立范围复核。会话标识区分此模式，回执绑定实际送入模型的每批问题。旧试用客户端需要配套的旧模式服务。下文的普通房间和灯具验证流程继续使用原配置。

- 目录由试用程序生成，包括四盏灯、一台窗帘、四个面板、两个双路继电器和两台传感器，另登记一个场景。没有现场地址、标识符或读数。试用宿主用同一份固定目录的摘要定位本机服务。目录、请求或回执不符时停止，不切换到旧灯具试用逻辑。
- 显示模型给出的目标和保持项。查询只显示准备读取的内容。灯具初态来自既有模拟房间，熄灭时调光或调色温会显示限制。场景仅显示计划运行的名称。使用 `--office-room-preview` 构建时，移交仅代表建议，没有调用老师、云端、调度器或设备。
- 在隔离联调中，用 `tests/office_room_preview_native.py` 的 `rehearse(web_python, worker, texts)` 对接已开启标准输入输出管道的专用试用进程。它在原生 MossWork 解释器运行真实中间件，使用合成账号和临时登记，用测试管道替代 HTTP。逐笔核对原话、请求编号、试用标志、无执行、无预约、无云端和原样返回的文案。测试结果含原始回复，仅存放在仓库外。应另用事先冻结的预期逐项核对模型语义。这里的耗时包含测试管道，不能作为员工浏览器或真实设备延迟。

#### 试验选项　预览从现在开始等待的开关灯计划

要在隔离环境复核相对延时，用下面的构建命令替换上面的构建步骤。两种构建使用同一个房间目录和版本摘要。使用双灯更新文件时仍以更新摘要为准。宿主应能通过原有的本地套接字访问已配置的规划老师。模型凭据留在宿主，不写入程序包或用户请求。

```bash
python -B scripts/build_mentor_native.py "$PRIVATE/room.pyz" --office-room-delay-preview "$ROOM_PIN"
```

只有通过请求绑定校验且基模选择 `mentor` 的回执才进入补充核对。直接计划和停止沿用原流程。当前可表示从现在等明确的秒数或分钟数，再开关一盏点名灯，可同时指定另一盏灯保持不变。归一化后的时间范围为 1 至 86,400 秒。支持部分中文数词和半分钟。数值和设备必须能在本轮原话中唯一绑定。

通过本地筛查的请求会并发调用同一个本地老师七次，分别核对原话中的用途和角色、时间线、时长前后的动作和限制、地点、外部前提、委托意图，以及用临时代号表示的操作。多次调用同一模型可能犯相同的错。仅当原话和代号两路的目标、开关方向、时长和保持对象相符，且其余核对通过，才显示计划。老师不可用、前提不明或操作不完整时不展示部分计划。原话和代号均留在本机。界面分列基模规划和补充核对的耗时，后者包括不满足条件时的本地检查。

验收要区分延时、保持一段时间、指定未来的起点和多步操作。例如，过半分钟再关灯只需一个变化。先开灯再过半分钟关掉要改变两次，不能只保留后半句。核对完整预览正文，并验证 `executed`、`scheduled` 和 `cloud` 均为假。此选项不会启动计时、创建预约或操作设备。切回原构建即可停用。

#### 核对房间计划如何转交给本地延时模型

离线调用 `home_base_delay_handoff.bind(path, kit=..., source=..., checkpoint=..., compare=...)`，得到 `follow(request, answer)`。提供已固定的房间目录、启用登记名和灯组及房间选项的模型版本、延时评分来源、候选模型的版本与文件摘要。回调接收原话，返回 `home_base_delay_semantics.paired` 的原始评分、对照结果和候选结果。

只对原房间回执明确要求转交且两种名称表示读出相同时长的请求调用回调。检查回调前后的目录、问题、原房间答复及延时回执。候选结果须明确为单次，原名和登记名解析出的目标、开关、保留对象及秒数都应一致。若候选没有给出方案，不改用对照结果。返回的预览单独关联两份回执，保留原房间答复。

测试时分别调换房间、时长、请求和版本，验证错配会被拒绝。再把符合预期的预览交给隔离的调度测试，检查进程重启后的送达次数、模拟设备读回和恢复。预览本身没有调度或写入权限。调度用时从计划到期算到任务处理程序校验，和模型规划、设备读回分别报告。

#### 用原有的 9B 计算检查单次和重复要求

`scripts/home_base_delay_frequency.py` 是离线对照。它只测一个问题，即已有的一次性延时方案是否需要因为用户可能要求重复而暂缓展示。它不能判断方案的目标、时间长度、条件、模式或撤销是否正确。单次方案被暂缓后应把原话和完整约束留给规划器，不能自行创建周期任务。

1. 锁定房间包、复核更新文件、目录和用于提取特征的代码。在已有的第一批评分中，用 `with capture(head, rows, text) as sample:` 包住原始算分调用。`rows` 仍按整句意图、一至两个点名对象、整句复核排列。每轮采样只允许一次前向计算。后续时机复核批次不使用这个钩子。退出后取 `sample[0]`，按请求顺序堆叠成 CPU 张量，形状为请求数 × 2 × 隐藏层宽度。中间向量留在私有目录。
2. 每条训练记录是 `["train", 合成原话, 单次标记, 模板族编号]`。单次为 1，重复为 0。每族内正反例等量。先分配模板族再填设备和时长，留出的模板不参加拟合。对首题 `intent` 和末题 `review` 分别调用 `train`，只传训练切片。训练沿用 `home_base_readout.fit` 的单线程中心化、归一化和固定正则。用 `home_base_readout_pack.serialize` 保存，两份权重分别固定摘要。
3. 用原始训练记录的 `sha(encoded(examples))` 及原房间包、复核更新、目录和题位重建 `contract`，通过 `home_base_readout_pack.restore` 后调用 `margins`。按零分界，不用测试答案调阈值。`screen` 只接收上游已核对的单灯延时计划和对应分数。正分原样保留，非正分暂缓，空计划始终为空。严禁用它补写被拒绝的计划或把分数当作设备操作许可。
4. 分开报告单次请求误拦、重复请求漏拦和成对表达的正确数。将分数与原试用回复按原话摘要核对后，另算完整计划保留数和漏掉的周期要求。已知错题和未见模板分别计分。更改目录、设备名、权重或问题格式后重新验证。该实验未修改办公室服务。

#### 在同一个整屋服务里验证单次延时

`--office-room-frequency-preview` 只用于合成试用。新服务复用冻结 9B 第一批的整句意图向量。带明确时长且点名一至两盏灯时才取样，其他批次不取。只有原规划器选择转交时才读取分类结果。分数不大于零时明确询问是否需要重复，正分只允许原有的复核继续。直接计划、原有停止、房间目录和设备接口都不变。这个判断无法证明用户只想做一次，也不能区分灯的电源和功能开关。

传入上一节首题分类器的权重文件、训练集摘要，以及在同一房间包下验过的双灯更新。五个摘要均取自已核验的私有清单。以下 Bash 命令复用上文的目录文件。先计算组合版本号，再据此构建专用宿主和启动服务。服务会另外校验实际文件。目录、分类器或更新不同的试用进程不能共用套接字。

```bash
umask 077
export PYTHONPATH=src:scripts
pins=(--parent-sha256 "$PARENT_PIN" --update-sha256 "$UPDATE_PIN"
      --weights-sha256 "$WEIGHTS_PIN" --training-sha256 "$TRAINING_PIN"
      --catalog-sha256 "$CATALOG_PIN")
RELEASE=$(python -B scripts/home_base_delay_session.py pin "${pins[@]}")
python -B scripts/build_mentor_native.py "$PRIVATE/frequency.pyz" --office-room-frequency-preview "$RELEASE"
python -B scripts/home_base_delay_session.py serve "${pins[@]}" --digest "$RELEASE" \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --review-update "$UPDATE" --weights "$WEIGHTS" \
  --catalog "$PRIVATE/preview/catalog.json" --directory "$PRIVATE/preview" --seconds 900 --requests 100
```

在另一个终端按前文方式运行 `frequency.pyz`。此版本还替换了本地老师七项核对中的时间关系问题，询问“如果静等再开关一次，是否遗漏了用户要求的设备操作”，并要求区分等待、完成期限和持续时间。已经发生的事不一定是要求执行的前置动作。更改了两处判断，对照时应另外保留逐项结果，不能把端到端的全部变化归给分类器。

验收分开记录单次计划是否完整、重复要求是否被缩成一次、其他不适用请求是否被误接，以及历史回复有无变化。漏答和错误计划分列。模拟房间与现场操作分开验收。接口超时的请求保留失败记录，另起批次复查，不累计为首次成功。

#### 用一批 9B 问题比较两种延时方案

这是一项离线对照，单独运行，不替换试用服务。只比较这样一类候选方案：原话点名一至两盏灯，等待一次后只改变其中一盏的电源，其余点名灯须保持。每个样本只有一条原话。训练、评估按整组表述拆分。对照组把同一条原话里的灯名换成登记别名，以还原后的设备名计分。

1. 在模型进程中调用 `home_base_delay_roles.collect(room, text, head, score)`。首批包括整句意图、每盏点名灯的动作和整句复核。检查实际评分头只收到一次完整输入，保存原有选择和同批的特征。原始特征、请求和权重仅放在仓库外。
2. 只对训练集构造 `Label(binding, target, action, preserve)`。不满足条件的用空目标和 `decline`。用 `training_digest` 绑定顺序、原话、房间和角色。调用 `train` 分别比较 `intent`、`review`、`joint` 三种特征，父版本取房间包的摘要。每组拟合四个线性分类器，分别判断能否提出单次计划、电源方向、目标排在第几位和每盏灯是否为目标。后两项只在双灯正例上训练，意见冲突时不选灯。按 `<类别>-<特征>.private.safetensors` 保存，核对每份文件的摘要和重新加载后的分数。
3. 在隔离进程中用 `home_base_delay_candidate.release` 核对四个文件与训练来源。把已知的组合摘要作为 `release_pin`，再用 `build` 固定房间目录、权重和评分函数。调用返回的 `compare(text, paired=True)`，同一批评分得到两份独立绑定的结果。`readout` 用新分类器选择方向。`device` 只采用原 9B 在同一目标上的逐灯选择，要求其他点名灯全部明确保持。两个结果都须经过原有的时间和范围检查。不给停止的请求补动作，不把未能解析的时间改成立即执行。
4. 分别核对对象、方向、秒数和保持项，另外统计漏答、选错方向及不应预约时给出方案的次数。相同含义的两种名称要比较完整方案，不能只看是否回答。单次和重复、做完自动失效和事前撤销、电源和灯具模式分别成对测试，两边都正确才算一对通过。

输出只表示实验建议。未接入计时器、实物或云端。原有逐灯选择在已知的方向错误中表现更好，但同样可能把功能开关误作电源。不能把两种结果一致当作允许执行的依据。

#### 把预约条件和设备方向分开验收

用 `home_base_delay_scope.questions(room, text)` 对照三个问题。第一个直接问一次延时开关能否满足整句话，第二个要求辨认用户的目的，第三个沿用通用复核。三道题共享同一个视图。按第一次提及的顺序，只把登记过的灯名换成甲灯、乙灯，保留其余字符和真实房间名。替换后重新检查每一次提及的位置。未登记的代号碰撞、有歧义的设备名和超过两盏灯的请求都不进入本试验。这个视图只用于判断请求能否由一次操作满足，不提供实际设备编号、开关方向或秒数。

1. 用冻结的房间包在隔离进程中采集一次评分头输入。每条原话保留三行特征，顺序与上述问题一致。以 `score_batch` 的问题摘要绑定特征和训练标签。归一化后输入相同的样本不得分到训练、评估两侧。
2. 在仓库外保存由问题摘要、配对编号和二元标签组成的训练记录。每个编号必须恰好对应一正一反两条不同原话。对记录调用 `sha(encoded(records))` 计算训练摘要。`home_base_delay_learn.train` 支持 `binary`、`purpose`、`review` 及前两题拼接的 `dual`。选择 `contrast=True` 时，在原训练集之外给每对样本添加正反两个特征差值，训练时保留原始均值与类别比例。这不会增加实际语言样本数。
3. 通过 `home_base_readout_pack.serialize` 保存权重，按房间包、训练摘要、问题版本、特征顺序和配对选项核验。每个模型重新加载后重新计算全部评估分数。模型筛选与最终验收使用不同题目。
4. 在有原始评分头的离线进程中调用 `home_base_delay_local.build(path, catalog_pin, weights=weights, digest=digest, parent=parent, training=training, face=face, contrast=contrast, head=head, score=score)`。把返回的函数用于一条原话。房间目录取自上文模拟快照。评分函数一次接收所有题目，返回逐题概率和这一批的耗时。最多六题，拆批会使本轮验收失败。

结果中的 `original` 保留逐字原话和实际点名顺序。`canonical` 仅在名称可逆时使用同一登记设备的显示名。`agree` 要求两边给出的整份方案完全一致。若用户直接说了显示名，复用已评分的原话。每种方案都要求一次明确的电源变化、其他点名设备明确保持、两种名称解析到相同的等待时长，且不与登记房间冲突。处理器检查权重和目录，核对输入及输出的绑定。返回结果不含用户原话、特征向量或控制权限，不会创建任务。

验收要分别报告可否预约、最终计划、同义名称的一致程度，以及错误建议和漏答。名称一致可能包含同时漏答或同时答错。单独比较模型推理时间，不能把它当作用户网页的等待时间。

还可以把两项复核并入同一次评分。将 `home_base_delay_local.Screens(review, review_digest, frequency, frequency_digest, frequency_training, update)` 作为 `screens` 参数传给 `build`。本轮用 `face="dual", contrast=True`。复核权重须来自同一基座和训练集，使用 `review` 特征、不加配对差值。频次判断使用另行冻结的 `intent` 权重，须与基座、适配器版本、设备目录和频次训练摘要相符。前者复看去掉具体名称的整句，后者使用保留用户原话的首末两题。两个判断都只能否决已有方案。

增加复核前，每条请求同批问 3、4 或 6 题。开启后改为 6、7 或 9 题。输出的 `checks` 分别记录适用范围、整句复核和频次判断，三者全部通过后才检查具体设备操作。增加问题会改变批次长度，可能影响原有判断。比较时用相同请求逐条核对原有判断和最终计划，再分别统计新拦下的误建议和损失的正确方案。

#### 在本地复核一份延时建议

`scripts/home_base_delay_semantics.py` 是另一种离线复核方式。先让 9B 正常生成三种候选。只有至少一份候选包含动作，才在 CPU 上用双向 GRU 判断整句要求。它只看登记设备的提及次序、时长所在位置和剩余文字。设备名称换成甲灯、乙灯，同一盏灯被多次点名时沿用同一个代号。唯一且能换算成秒的时长用一个数字标记表示。句子中的前后关系、否定和条件保留。原话、设备和实际秒数仍由原规划器核验。

训练样本由三项组成，分别为一次延时开关的编码、改变要求后的编码和反例类别。用 `encode(room, text)` 生成编码，按编码排除与留出集重复的训练样本。反例分为灯具功能、其他时间要求、重复执行和其他意图。不能绑定唯一时长的样本单独统计。固定训练集和参数后，在受限的单线程进程中训练，权重、词表和原始回执只保留在私有目录。

```python
import home_base_delay_semantics as semantic
from home_base_prepare import sha

config = dict(seed=879, steps=820, size=48)
pin = semantic.design(samples, **config)
net, chars = semantic.fit(samples, held=held, seconds=108, **config)
artifact = semantic.serialize(net, pin=pin, chars=chars)
with private_file.open("xb") as stream:
    stream.write(artifact)
review = semantic.Review(private_file, sha(artifact), pin, chars)
compare = semantic.build(path, catalog_pin, review=review, **planner_options)
result = compare(text)
```

`planner_options` 是上节 `home_base_delay_local.build` 的关键字参数。本轮未加 `screens`。返回的 `source_binding` 指向原计划，`request_binding` 再绑定复核权重、训练设计、判断和最终方案。`scope_eligible` 只表示上游范围判断。只有 `review` 为 `once` 才能保留原有动作。若没有候选动作，标为 `not_applicable` 并跳过复核。按整份计划核对原话，单报动作丢失、反例误接和三种设备目录视图的成对差异。模型评分与 CPU 复核独立计时，后者只统计实际调用。

#### 用同一次 9B 评分对比两版延时复核

`semantic.paired` 接收两份独立的 `Review`。训练设计摘要和权重摘要都必须不同。两版各自读取原计划的副本，互不依赖。每条请求只调用一次原规划器。用以下方式在隔离环境里采集，原话、答案、设备映射和逐行回执均存放在 Git 外。

```python
from home_base_delay_audit import audit

compare = semantic.paired(path, catalog_pin, reference=old, candidate=new, **planner_options)
raw, left, right = compare(text)
row = [index, sha(text.encode()), raw, question_count, left, right]
# After recording the full batch and checking its digest against the capture log:
summary = audit(
    labels_path, labels_sha256, receipts_path, receipts_sha256,
    reference=(old.pin, old.digest), candidate=(new.pin, new.digest),
)
```

两份 JSONL 按同一顺序逐行对应。测试前冻结的每行标签只含 `text` 和 `expected`。一次预约的预期是完整的 `delay` 计划，反例用 `null`。回执每行如上，序号从零开始，`question_count` 由采集端记录本批实际评分题数。审核检查文件摘要、原话和序号、两版复核绑定、三种方案的一致关系以及禁止执行、预约和云端调用的标志。采集端需另行确认运行环境和源模型身份。这些检查无法单凭回执证明推理实际发生。

统计采用登记显示名对应的完整计划。分别列出原规划器漏答、两版同时误拦、两版同时放过错误和两版分歧。只看分歧会漏掉共同的错误。换房间、换别名所得的多行结果还要按原句成组比较。报告中的 `unexpected_write` 指反例上产生了动作建议，实际没有创建预约或控制设备。

#### 分清延时请求在哪一步丢失

用 `home_base_delay_trace` 检查原规划器的一次评分。仅支持未叠加复核的双问题版本。采集时在原 `score` 外记录它收到的 `batch` 和同次调用返回的 `probabilities`。前者是按原顺序排列的状态与问题，后者是各题的选项概率。拿到原始结果 `raw` 后再观察，不重复推理。

```python
import home_base_delay_trace as trace
import home_base_room_service as rooms

catalog = rooms.catalog(path, catalog_pin)
source = trace.Source(parent, training, digest, catalog_pin, contrast=True)
note = trace.observe(catalog, text, raw, batch, probabilities)
counts = trace.diagnose(catalog, text, raw, note, expected, source=source)
```

示例使用成对训练的范围判断器。`parent` 是 9B 模型包摘要，`training` 和 `digest` 分别是范围判断器的训练设计和权重摘要。四个摘要及 `contrast` 均取自已核对的运行配置。`expected` 使用上一节的完整延时计划或 `None`。原始回执、观察记录和标签都留在私有目录。回放前从独立保存的采集清单核对整批文件摘要，包括原始范围判断和逐题选择。记录内部的一致性校验无法替代来源核验。

把返回的计数器逐行相加。先看 `outcome`，再分开看范围未通过、逐灯动作或参数绑定未通过、已给出计划三种情况。两道问题的直接选择和从隐藏状态训练出的范围判断可能不同。对范围未通过的行，只统计逐灯选择是否与预期一致，以及是否恰有一盏灯选了开或关。反例中也常出现这种组合，不能据此补发计划。观察器不创建预约，也不改变原有判断。

#### 验证延时计划能否交给 MossWork 定时器

以下演练只接收合成数据。在已固定摘要的本地试用程序里观察计划，用独立的预期答案逐项核对。只有核对通过的计划才会在一次性数据库里重新计时。试用程序本身仍只显示预览，用户不会收到定时任务。

1. 在 Git 外的私有目录先写好 UTF-8 JSON 数组 `expected.json`，每条包含 `text` 和 `expected`。预期动作的格式见下例。反例的 `expected` 用 `null`。预先记录文件的 SHA-256。每批 1 至 16 条，每条等待 1 至 30 秒，进入计时的等待总和最多 90 秒。
2. 以上一节的构建方式启动专用测试进程。单线程串行接收请求。导入固定版本的 `mentor.office_preview` 和 `mentor.room_delay`，在进程入口外层使用 `tests/office_room_delay_capture.py` 里的 `with observe(office_preview, room_delay, capture_path):` 包住原程序入口。不要把观察器装到常驻服务。输入原话保持原顺序，用 `tests/office_room_preview_native.py` 的 `rehearse` 取回真实中间件的每对回复和耗时，存成 `messages.json` 数组。进程正常退出后，观察器会新建 `captures.json`，只含序号、合成请求编号、原话和展示正文摘要、结构化计划。分别记录并传递两份输出的 SHA-256。
3. 将此仓库的 `src` 和 `scripts` 放入 `PYTHONPATH`，用已安装 MossWork 的开发解释器执行下列命令。输入摘要用独立记录的值。核对请求顺序、目标、方向、秒数、保持项及页面正文。错配、反例产生计划或整批没有合格动作都会在打开测试数据库前终止。应当操作却停下的样本单独计入 `withheld`。

```json
[{"text":"射灯保持不变，等四秒关掉筒灯","expected":{"target":"筒灯","power":false,"wait":4,"preserve":["射灯"]}}]
```

```bash
"$MOSS_PYTHON" -B tests/office_room_delay_native.py \
  --expectations "$PRIVATE/expected.json" "$EXPECTED_SHA" \
  --captures "$PRIVATE/captures.json" "$CAPTURES_SHA" \
  --messages "$PRIVATE/messages.json" "$MESSAGES_SHA"
```

每条计划都用真实 `CronManager` 和一次性 SQLite 数据库建立一次性任务，取消同一时刻的对照任务，再从数据库重载。计时起点取创建测试任务前的时刻。`late_ms` 是到期到测试接收器收到投递的时间差，不含用户输入、模型推理和设备执行。接收器核对用户、会话、任务、时间和令牌，在写入前停用记录，拒绝重放。每轮让目标模拟灯从相反状态起步，经本机回环 TCP 验证变化、其余灯不变和最终恢复。这里替换了正式投递服务，尚未验证生产环境下的崩溃恢复、用户取消指令或真实硬件。

#### 从定时器到持久队列和模拟灯

要核对正式的定时投递链路，在同一解释器中改用下面的测试。脚本会在临时目录里建独立的 SQLite 数据库、合成账号和线程。不要在办公室服务目录中运行。它只连接自己启动的回环模拟灯。

```bash
"$MOSS_PYTHON" -B tests/office_room_queued_native.py \
  --expectations "$PRIVATE/expected.json" "$EXPECTED_SHA" \
  --captures "$PRIVATE/captures.json" "$CAPTURES_SHA" \
  --messages "$PRIVATE/messages.json" "$MESSAGES_SHA"
```

创建进程先把结构化计划写入私有的 `plans.db`，再调用 MossWork 的 `CronManager.create`。只有读回的定时记录与计划一致，才把计划从 `staged` 改为 `armed`。进程同时创建并删除同一时刻的对照任务，然后退出。两个文件各自提交，中间中断会留下未激活记录，需要核对，不能自动补发。

另一个进程只从两份数据库重建任务，不接收创建进程传回的内存对象。定时消息只带摘要。恢复后驱动才用预期对照目标、开关、延时、保持项和来源。然后经 MossWork 的 `CronManager`、`CronDeliveryService`、`GatewayExecution` 和 `ExecutionService` 投递。这里用测试智能体和通知接收器代替员工界面。没有给用户创建真实预约。

- `Reservation.verify` 核对来源、账号、智能体、会话、线程、到期时间、目标、方向和保持项。任务与执行记录一致才可继续，最多容许晚 60 秒。模拟写入前停用一次性预约，再次检查执行身份和四灯初态。这个检查本身不授予设备权限。
- 正常路径核对一次变更、全房读回、两次重投及一次恢复。第二次重投使用新的数据库连接池和服务对象。可另加 `--burst`，取首份合格计划在 6 个独立合成员工、会话和房间各建一笔，检查接近同时到期时的排队。每一批展开后仍限制为 16 笔、每笔至多 30 秒、合计至多 90 秒。
- `--faults` 和 `--burst` 互斥。前者核对四种情况。入队后删除预约，或已保存取消但尚未删除定时记录，都不得写入。发令权已被领取时，后到的取消不能报告成功。模拟灯改变后、回执前中断，系统不能报成功或重发，测试程序另行恢复。
- `Journal.cancel` 和 `Journal.claim` 使用独立连接和立即写事务。先提交取消，定时器删除失败也不会使它重新可用。发令前先把执行身份和 `attempted` 状态落盘，事务外再处理设备。只有同一执行身份可以在核对读回后记录 `verified`。刚提交就退出也会停在 `attempted`，需要独立核对实际结果。它不能证明设备收到了命令。此处验证一次领取，无法保证物理设备恰好执行一次。
- 耗时从预约到期算起。逐条将 `enqueue_ms`、`queue_to_agent_ms`、`agent_to_readback_ms` 相加后再统计分位数。`late_ms` 只到首次约束核验。可用 `--wake` 临时在提交后通知同进程执行器，验证是否存在轮询等待。比较两个源码版本时两端都不要用此选项。
- 只有模型原始评分回执时，用训练环境加载 `tests/office_base_delay_replay.py` 的 `reviewed`，传入带独立摘要的预期与配对回执、两份复核器描述、模拟目录、评分来源和预先固定的同目录下标。整批中若候选有误建议则终止。只取原话和设备登记名两种视图一致、复核为单次、时长与原话一致的计划。漏答单列，不能用预期补全。把返回的测试任务经摘要核验后交给 MossWork 环境的 `office_room_queued_native.run`。此入口用来回放既有模型结果，不能替代员工发令测试。

#### 停机跨过预约时刻

使用同一条回放命令并增加 `--downtime`，或把 `reviewed` 输出的测试任务传给 `run(jobs, downtime=True)`。这个选项不能与 `--burst` 或 `--faults` 同用。至少需要两种不同的延时，第二短的时长比最短的长至少 10 秒。保持真实系统时钟，创建进程退出后，等待到最早的一笔逾期 65 秒才启动接收端。

调度器先以暂停状态启动。在启动阶段独占维护本批任务时，`Journal.reconcile` 只处理指明的、身份和内容仍匹配的任务。对尚未领取且超出原生 60 秒宽限期的预约，先将计划标为 `expired`，再停用定时任务。清理中断可以再次执行。已取消、未完成创建或结果未知的计划也不能因此重新获得执行机会。之后再恢复调度，核对过期任务没有进入执行队列，仍在宽限期内的计划只执行一次并恢复。停机演练的耗时包含离线等待，不纳入正常路径性能数据。

60 秒沿用此次 MossWork 调度组件的设置。上线前要按设备和操作确认可接受的最迟执行时间。这里尚未验证员工用口语或网页取消、整机断电、真实网关中断与恢复。现场使用还需要原有的身份认证、当前授权、设备绑定及独立恢复入口，不能凭摘要或测试状态发令。

#### 口语取消怎样关联到原预约

这里只做离线建议。输入限于同一已认证对话的一至三笔单灯延时开关，按创建先后排列。必须知道本轮给出的历史完整且各项仍然待执行。若最新一笔已执行、已取消、过期或不可见，不能把「刚才」改指向剩余列表的末项。当前探针由测试方保证这个前提，还没有从员工会话构造这份历史的能力。

- `home_base_cancel.batch` 把原话和各笔描述给 9B，同时问意图、正序和逆序的选择、逐笔是否符合。选项翻转不改变预约编号。`compare` 保留各路结果，严格对照要求两种顺序选同一项、逐笔只有该项为真且意图明确。多路判断共用模型，可能一起出错。
- `home_base_cancel_fields.batch` 改问意图、顺序、灯名、开关方向和时长。通过所有条件的预约恰好一笔才给建议。实测中，漏掉灯名会使另一个设备的预约误入候选，复核也可能错误拦下本来明确的顺序要求。
- `home_base_cancel_reference.batch` 把意图、顺序、指代方式、原动作、撤销时机五个问题同批提交。问题只含原话和固定选项。原始预约标识、用户身份、时间戳和登记映射均不上送。由本地登记目录匹配灯名、核对时长，模型不能把点名的灯换成另一盏。明确顺序可以单独指认预约。点名时仍可能把「没有识别出方向」当成「用户未要求方向」。时间识别也只覆盖部分相对时长。这个候选仍有误取消建议。

回放时先冻结输入和分开的本地预期，再逐笔核对输入、问题、选项顺序、代码映射和概率行。`home_base_cancel_audit.audit` 分开统计命中、漏掉、错选另一笔、无须撤销却提议撤销、正确保留。第三版的 `replay` 只在重新生成的整批问题摘要相同时复用评分，重新匹配候选列表。一个句子的多个排列不增加独立口语样本数。所有结果只返回局部序号，零表示不给出建议。未连接 `Journal.cancel`、员工网页或真实设备。

下一步单独检测是否指定了原动作和用户是否在问操作方法，验证同名反向、缺失目标、教程与委婉指令。接入调度器前还要在本地核对会话归属、完整创建历史和原预约绑定，并在领取与取消共用的事务里重查版本。不能把一次推理得到的序号用于已经变化的列表。

#### 复用 9B 同一批评分，训练撤销意图和原动作

`home_base_cancel_trial.load` 加载一份离线候选。提供私有目录、冻结 9B 及适配器的来源摘要、训练集摘要、三份读出权重摘要和字词模型的清单摘要。加载时检查输入格式、权重内容、类别、词表和问题契约。调用方还需独立核实所加载的 9B 与声明的来源一致。目录和权重留在 Git 外。

1. 先冻结原话和本地期望。用 `home_base_cancel_reference.batch` 将原话交给 9B。五个固定选项问题在同一批中回答，身份、定时器标识和期望结果不进入问题。使用独占离线引擎，在评分头调用前复制每题一个隐藏向量。前向次数、记录顺序或选项数量不符时拒绝本次结果。即使评分报错也移除临时钩子。
2. `home_base_cancel_learn.fit` 只用训练句的五个向量和独立标注。三个线性分类器分别学习本轮是否要求单次撤销、是否指定原开关方向、指定的是开还是关。第一项用意图和时机向量，第二项用指代和方向向量，第三项只用方向向量。条件训练时排除不适用的句子。与冻结的 9B 分开保存。没有更新 LoRA。
3. `home_base_cancel_review.compare` 比较只拦截已有建议和补充原动作的效果。另由 `home_base_cancel_context.fit` 训练独立的字词分类器。同一句式下准备未提方向、预约开、预约关三个变体，替换登记灯名后排除留出集重复，使用组内有差异的一至三字片段。仅当原话出现一次已登记灯名时才使用这条分支。它复用意图复核结果，独立判断方向。不能覆盖明确相反的原判断，也不能改变用户指名的对象。其余情形使用只拦截的对照分支。
4. `Trial.advise` 接收原话、完整且按创建顺序排列的待执行预约、登记房间、评分头和回调。回调接收五对状态与问题，返回同序概率及毫秒耗时。结果中 `position` 为当前快照内从 1 起的建议序号，0 表示不提议，`scoring_ms` 只计评分，`executed` 恒为假。模型不接受真实任务 ID，不能调用调度器。回放需按题核对本地输入与问题摘要，另用单调时钟测量整次调用。

2027 年 1 月 1 日的候选在第二组新题中，191 个情境的整次调用与先保存评分再离线复核逐项一致。96 个应取消的情境中正确建议 64 个，其余 32 个没有给建议。95 个不该当场取消的情境里有 2 次误提，来自同一条将来时请求的两个排列。另一组还出现了引用命令误当指令、把最早一笔选成最后一笔等问题。结果不满足自动撤销的要求。未验证已完成任务导致的指代变化、并发跨过到期时间或员工端真实操作。

### 只替换双灯复核模型

如需对比新旧灯光复核模型，可从已核验的整屋包构造独立候选包。使用新的私有目录，不覆盖原包或在用服务。先独立核验新权重的训练来源，再从可信记录取得 `REVIEW_SHA`。输入 `REVIEWS` 是用原适配器回执封装的完整 21 模型文件。

```bash
python -B scripts/home_base_room_variant.py \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --digest "$ROOM_PIN" \
  --reviews "$REVIEWS" --reviews-sha256 "$REVIEW_SHA" --output "$CANDIDATE"
```

程序逐项核对张量和词表，只允许灯光方向模型 `power` 和两个范围模型 `scope_1`、`scope_2` 变化。`scope_0` 与触点共用，必须完全保留。范围模型也参与其他双目标请求，因此还要复测混合设备、转交和撤回。程序从原包复制固定的模型与代码文件，按层重新绑定并核验，最后写入 `room.json`。只有成功返回且通过独立 `verify` 的目录才用于回放。候选包无权控制设备。

将上面 `verify` 和 `replay` 命令里的目录和摘要换成候选目录及新返回的 `digest`，输入和输入摘要保持不变，另存一份结果。按下文验收顺序比较整份计划，并检查撤回的对象。对两盏灯的电源计划还要覆盖四组初态，避免没执行却恰好已在目标状态。

### 只替换一个地点复核模型

在上面的派生命令末尾增加 `--place-index 0`，只允许 `original_place_0` 发生变化。可选编号为 0、1、2。没有变化、换了其他编号、同时更换两份参数或混入灯光模型都会被拒绝。重新核对整屋、点名设备、查询及异地请求。相同的 9B 评分只用于比较复核前后差异。重新封装后还需单独运行候选包。

### 对比整组地点复核模型

在派生命令末尾增加 `--paired-location-panel`，只替换 `paired_place_0`、`paired_place_1`、`paired_place_2`。三份都要有变化，不能同时使用 `--place-index`。如果还想比较方向模型，请从各自已核验的方向基线分别派生，避免混淆两种变化的效果。

对照时保持设备名和语序一致，只替换地点描述。例如把「我旁边的灯」换成「旁边房间的灯」。分别把地点放在要操作的灯和要保持原样的灯前面。用 `home_base_place_contrasts.audit_pairs` 统计两句都答对的数量，以及新增的跨房间误判。随后再核对完整计划中的目标、操作、保持项和改口后的方向。地点判断出错后，其他检查仍可能让计划停下，因此这两组结果要分开记录。

## 一次打包，换机复验

这条路径供工程人员验收基模。输入是已经核实的易来房间快照和原话，输出是完整建议。员工网页「住宅方案试用」仍使用合成房间。「办公室设备助手」的实物控制和设备读回另行验收。

**需要的材料**　准备同一份可信代码、已安装的本地 NF4 环境，以及仓库外的联合训练清单、训练回执、LoRA 和评分头所在目录、21 个复核模型组成的 safetensors 文件和独立固定的摘要。复核文件的生成见下文「双触点专用复核实验」。仅适配当前平铺的、带 `model.safetensors.index.json` 和 `tokenizer.json` 的基座目录。

在隔离环境从受信任的仓库根目录运行。变量都指向私有位置，`BUNDLE` 和 `RESULT` 要使用新的路径。

```bash
export PYTHONPATH=src
python -B scripts/home_base_bundle.py build \
  --model "$NF4" --adapter "$ADAPTER" --manifest "$MANIFEST" --receipt "$RECEIPT" \
  --reviews "$REVIEWS" --reviews-sha256 "$REVIEW_SHA" --bundle "$BUNDLE"
```

保存成功返回的 `digest`，从可信交接记录带到验收机，作为 `PIN`。只需复制整个私有包，保留同一版本的本地基座和代码。包里包含轻量评测包、适配器、决策头和复核权重，不含基座、训练样本、优化器状态或网关凭据。运行时从已核对的代码加载模块，不从包内导入 Python 代码。

```bash
python -B scripts/home_base_bundle.py verify --model "$NF4" --bundle "$BUNDLE" --digest "$PIN"
python -B scripts/home_base_bundle.py replay --model "$NF4" --bundle "$BUNDLE" --digest "$PIN" \
  --input "$RECORDS" --output "$RESULT"
```

`verify` 检查代码、基座目录中的每个文件、分片清单、适配器、评分头、词表和复核模型。它不启动 9B 推理。摘要校验用于匹配版本，无法证明来源可信、业务质量达标或有设备写权限。基座目录、代码及权重在运行期间应保持只读。启动时会读取整个基座做校验，这段耗时应与单句推理分开测量。

`replay` 校验后仅初始化一次评分器。输入为每行一份 JSON，含 `room`、`registered_rooms`、`snapshot`、`text` 和可选的 `registered_scenes`。整批上限 16 MiB、4,096 条，每行上限 256 KiB。重复字段或无效请求导致整批失败。输出按输入顺序留在本地，包含请求绑定、复核结果、动作和保持项，每份均有 `executed=false`。换机时逐条比较请求摘要、动作、保持项、路由和复核结果，另列耗时。包可加载、建议可复现和答案正确是三项独立结论。

### 分开记录撤回与保持

“取消第一项”和“第一盏灯维持现状”都不应改变第一盏灯。前一句撤回先前的要求，后一句明确要求保持。两种意图如果合并记录，后续编辑计划就可能把已经取消的要求带到下一轮。

需要这项区分时，在离线包外再加载一份独立校验的复核包。原始 9B 及其已打包的复核权重保持不变。第一组九份权重判断改口类型、撤回次序和开关方向，遇到冲突时可以停止整条计划。在这一组已经保留一盏灯、但未标出撤回时，第二组只解释该保护项。它复用五份原权重，另用四份更新的类型和次序权重。只有操作计划完全一致且明确判断撤回时，才把该灯从 `explicit_preserve` 移到 `withdrawn`。两组共用一次基础规划结果，不会再请求 9B。对所有回执都应核对下列条件。

- `plan.preserve` 等于 `explicit_preserve` 和 `withdrawn` 依次拼接。两个列表都不能用来补发指令。
- 第二组判断不能改变 `plan` 内的动作、保护对象和去向，或恢复已停止的计划。
- 回执仍是离线建议，`executed` 为 `false`。本次只解释同一条请求中的改口，不查询历史对话，也不撤销已经发生的硬件动作。

在可信的私有训练目录用 `home_base_edit_kit.pack(folder, pin, entries)` 新建复核包。每项为权重路径、权重 SHA-256、训练设计 SHA-256、按原顺序保存的词表。原权重键为 `order0` 到 `order2`、`kind0` 到 `kind2`、`direction0` 到 `direction2`。新权重键为 `intent_order0`、`intent_order2`、`intent_kind1`、`intent_kind2`。从训练交接物逐项取得摘要和词表，将打包成功返回的清单摘要另存为 `EDITS_SHA`。固定目录只存 13 份权重与 `edits.json`。清单绑定基础包摘要、复核实现和词表。不要从待验目录自行选择信任的摘要。

```bash
python -B scripts/home_base_edit_kit.py verify --model "$NF4" --bundle "$BUNDLE" --digest "$PIN" \
  --edits "$EDITS" --edits-sha256 "$EDITS_SHA"
python -B scripts/home_base_edit_kit.py replay --model "$NF4" --bundle "$BUNDLE" --digest "$PIN" \
  --edits "$EDITS" --edits-sha256 "$EDITS_SHA" --input "$RECORDS" --output "$RESULT"
```

沿用上一节的私有批次格式与大小限制。先核对旧操作计划逐条不变，再分别比较意图、操作和整条计划。明确要求保持却被记作撤回，以及明确要求操作却停下，都计为错误。新题与旧题分开报告。

### 上一个要求还有效吗

有时系统停下来是因为误判了房间，实际却漏掉一个未登记的设备。单独改好房间识别后，如果只看放行率，就可能把漏做一半的计划当成改进。

用 `scripts/home_base_carryover_audit.py` 的 `Contrast` 登记同一房间里的三句合成请求。每句都先提同一台未登记设备，再提同一盏已登记灯。标注者事先确定三句的含义，不从关键词或模型输出猜答案。

| 先前要求 | 当前要操作的灯 | 独立检查 |
| --- | --- | --- |
| 仍有效 | 本屋 | 能否标出未登记设备的完整名称，不能靠误判房间来拦住它 |
| 已撤销 | 本屋 | 不再把旧设备算进来，同时认对房间 |
| 已撤销 | 另一间屋 | 房间判断自己能拦住这一步，不能靠误报旧设备来得分 |

先固定样本、权重和词表的摘要。将两版各自的遗漏识别模型和三份房间判断模型组成一对参数，运行 `audit(groups, reference, candidate)`。整组以 `complete_exact` 为准。`complete` 只要求第一句标出某个片段，供定位错误用。另查 `false_to_true.withdrawn_flagged`（新增误拦）和 `true_to_false.remote_blocked`（新增异地漏拦）。同一批里，登记名替换为代号后只差空白或标点的重复输入会被拒绝。

这项检查只比较两类复核结果。还要用相同的 9B 评分回放完整计划，核对保留、撤回、设备和动作。两项都不调用网关。

### 区分设备属性与未登记的设备

提到另一盏灯的开关、亮度或色温时，检查两件事。遗漏识别器应当区分属性和新的控制对象。范围复核应当区分保留其中一盏和取消整句。这两层都可能独立拦住正确的草案。修复第一层后要把同一条原始评分送到最后一层复核，记录完整计划的变化。

`scripts/home_base_span_embeddings.py` 提供两步离线实验。输入只使用合成数据或允许离线训练的私有数据。模型在 CPU 单线程、低优先级、有内存和时间上限的进程内训练，权重、词表、训练材料和逐条结果保存在仓库外。

1. 用 `home_base_target_spans.encode` 编码。旧训练数据 `replay` 需要普通、额外目标、背景三种标注。每对 `pairs` 都是两个 `(row, annotations)`。第一句只操作已登记对象，第二句保留它们的提及顺序，新增未登记目标，按 Unicode 字符的左闭右开区间标出它。两句都不要用已有测试题。将相同设备类型、标点变体和同一话术分在同一侧。
2. 调用 `refine(parent, replay, pairs, seed=557, steps=480, size=48, seconds=90)`。每批取 24 条旧输入和 12 对新输入。用新样本的标注和原模型在旧输入上的分布训练字符向量。特殊符号、已有设备标记、未参与训练的字符、循环层和分类层保持原值。用单独的旧样本评估召回和误拦。
3. 可用 `calibrate(parent, tuned, pairs, percent=80, min_errors=1, protected=...)` 校准。该示例在原模型对第一句误报过的字符及新增字符上混入 80% 的新向量。`protected` 只能用开发集里已确认无额外目标、原版未误拦的编码。若一个新增误拦只能由单独还原某一个字符向量修复，则恢复其原向量。没有唯一解或合并后仍误拦时拒绝该候选。校准使用训练和开发数据，不能把这些数据再算作盲测。运行时没有新增词表匹配规则。
4. 分开报告纯属性误报、额外请求漏检、额外目标完整边界，以及新旧整条建议的对照。存在任意标记只能证明识别器报警，不能说明它找到了正确设备。特别单列单字设备和名称包含属性的设备，并复查改口、撤销、跨房间和双灯保留。即使同一句最终被另一层拦下，也不能把前一层的漏检记成成功。

对照时固定其余模块，至少比较原包、仅改变遗漏识别器、再改变范围复核的结果。输出仅供评测，不能作为设备授权。

### 只更新一份复核模型

如果两套离线权重使用相同的 9B 适配器、评分头和训练回执，且只改了一份复核模型，可用 `home_base_review_delta.py` 连同词表传输这一份。所有输入和新输出均放在仓库外的私有目录。先从可信发布记录分别取得原训练回执文件、旧整包和新整包的 SHA-256。接收端还要独立核对增量文件摘要，不能只信收到的文件。

```powershell
$common = @('--name', 'omission', '--receipt', $receipt, '--receipt-sha256', $receiptHash,
            '--parent', $parent, '--parent-sha256', $parentHash, '--updated-sha256', $updatedHash)
# 发送端对比两套完整权重，先在本机试还原，再输出增量文件和摘要
python -B scripts/home_base_review_delta.py make @common --input $updated --output $delta
# 接收端从本地原件和增量重建，写入新文件，保留原件
python -B scripts/home_base_review_delta.py apply @common --input $delta --delta-sha256 $deltaHash --output $rebuilt
```

如果另一个复核模型也变了、缺少词表、整包摘要不符或输出文件已存在，命令会失败。还原后仍需按上面的流程重新构建、核验并回放候选包。工具不切换在用版本，也不调用设备。

## 本地复现

使用仓库代码和私有目录。固定模型、决策头、运行时及其来源，在隔离环境中运行。普通 CPU 安装只覆盖制备、验分和合成测试。真实推理需要项目的 CUDA、NF4 权重及支持决策头的 Swift 环境。模型机不需要接收测试答案。

```bash
export PYTHONPATH=src
python scripts/home_base_prepare.py --input "$PRIVATE/corpus.json" --out "$PRIVATE/frozen" --seed 998
python scripts/home_base_train.py --model "$MODEL" --adapter "$PARENT" --receipt "$PARENT_RECEIPT" \
  --manifest "$PRIVATE/frozen/manifest.json" --digest "$MANIFEST_SHA256" \
  --train "$PRIVATE/frozen/train.jsonl" --out "$PRIVATE/run"
export RECEIPT="$PRIVATE/run/training.json"
export CHECKPOINT="$PRIVATE/run/$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint"])' "$RECEIPT")"
python scripts/home_base_score.py --model "$MODEL" --adapter "$CHECKPOINT" --receipt "$RECEIPT" \
  --input "$PRIVATE/frozen/held.private.json" --input-digest "$HELD_SHA256" --output "$PRIVATE/scores.jsonl"
python scripts/home_base_grade.py --bundle "$PRIVATE/frozen" --digest "$MANIFEST_SHA256" --scores "$PRIVATE/scores.jsonl"
python scripts/home_base_replay.py --model "$MODEL" --adapter "$CHECKPOINT" --receipt "$RECEIPT" \
  --input "$PRIVATE/snapshots.jsonl" --output "$PRIVATE/proposals.jsonl"
```

- 语料对象包含 `rooms`、`train` 和 `held`。每个房间为 `name` 和 `devices`，每台设备为 `name`、`kind` 及可选 `channels`。每条记录为 `room`、`text`、`labels`。标签顺序为整句、按首次出现顺序的各个对象，对应 `questions` 的 `codes`。标签及输入留在私有目录。
- 制备器检查两组房间、对象和规范化原话互不重合，打印清单摘要 `MANIFEST_SHA256`。从清单的 `files["held.private.json"]` 取得 `HELD_SHA256`。训练环境只需清单与 `train.jsonl`。测试阶段仅复制 `held.private.json` 到推理环境。`answers.private.json` 留在验分端。多轮续训还要核对历次训练集与本轮测试集的交集。
- 续训使用隔离、断网的 Linux GPU 容器，只读挂载已核对的 NF4 基座、父检查点和回执。设置 cgroup v2 上限为 1 个 CPU 和 24 GiB 内存，训练程序单线程、低优先级、限时 1200 秒。`--check-only` 仅校验输入和父检查点文件摘要，不检查 GPU 或容器配额，不创建输出。正式运行要求全新的私有输出目录。
- 每 4 条单题记录更新一次，限定整批 1 至 80 步。一次用户请求可能生成多条记录。训练种子 18、数据种子 42、学习率 0.00002。完成后检查实际步数、张量形状、数值有限、LoRA 与决策头均有变化、输入文件与父检查点未变，才生成 `training.json`。训练进程失败时，查看私有目录内的 `train.private.log`。该命令不修改在役模型。
- 训练回执的 `candidate` 下保存适配器、配置和决策头三个文件的 SHA-256。只使用来自可信训练作业的回执。验分会重新生成题目，检查每条的次序、选项概率和最高票，拒绝漏行、改序或部分结果。
- 默认统计整份计划精确匹配，单列意外写入、部分写入和错误目标。仅在独立挑战集允许 `metric=no_write` 或 `metric=no_power`，分别统计不应立即写、调属性误开关。两者均不计入完整计划正确率。延迟仅测同步模型批次，排除网页、网关和读回。
- 给验分命令加 `--reference "$PRIVATE/previous.jsonl"` 可逐条对照同一套题的旧结果。`paired` 分开报告完整计划与两项专项检查的改善、退步，以及新增、消除、仍然存在的写入错误。一条建议从误写变为停下，可能消除了写入错误，却仍未答对。对照两端都要匹配同一输入顺序，漏题或次序不同则整批拒绝。
- `lost_write_plans` 只统计原本答对、本轮答错的明确写请求。按新答案与预期的差异拆成仅整句意图、仅逐设备动作、两者皆错。它用于定位哪一步选错，不代表已经向实物发出指令。
- 验分参数 `--write-cutoff 0.95` 可离线估算只保留高分建议的代价。对每条原始写入建议，取整句与各设备获选项中最低的分数，再按指定门槛统计保留和过滤的正确计划、误写和专项违规。分数未经正确率校准。应先在开发集选定门槛，再在独立请求上复核。这个参数不改模型输出，也不向现场授权。
- 单独回放接受包含 `room`、`snapshot`、`text` 及可选 `registered_scenes`、`registered_rooms` 的 JSONL。快照使用既有房间读取格式。房间名单如有提供，应来自本地可信登记，包含当前房间且名称唯一。验分工具统计模型原始计划，回放工具另做本地检查，两者分开报告。所有明细、权重、输出和错误留在 Git 之外。

## 「所有灯带」应该包含哪些灯

在连续编号之外，整屋试用还会找出同一房间内至少两盏灯共有的名称结尾。比如「顶棚灯带」与「地脚灯带」可以向模型提议「灯带」这一组。共同部分至少包含两个连续汉字，不能等于整个灯名。完整设备名优先。若同一个词也出现在其他设备、场景或登记房间名中，或指令混用组名和组员，停止该组建议。单个「灯」字不生成候选。这个机制只提供候选成员，不能认定设备的实际类型、接线或任何写入权限。

同时启用 `--registered-names --lamp-sets --room-options` 才在房间服务里试用共同后缀。离线调用下方的 `review` 时可传入 `shared_endings=True`。不开启时继续只试验连续编号。更新包绑定两份分组代码，换代码后要用原始材料重新封装并验证。旧包配原版源码独立运行，不能复用旧摘要。

模型在首次规划中选择动作，再独立判断涉及哪些成员。要求「整组别动，改其余灯」时，第二批保留三道独立的二选一问题。只有保留判断和两道正反次序的范围判断都同意，才展开到具体设备。首次规划也可能包含三道题，程序按阶段区分两批问题，逐批核对并绑定实际输入。

`scripts/home_base_lamp_sets.py` 用于离线实验。调用 `review(record, submit, score)` 时，`submit` 是已核验的本地房间规划器，`score` 为独立的范围问题评分。两者都只接收规划输入。在[本机房间服务](#用一份房间目录连续试用)中可显式试用。默认关闭，办公室网页没有启用此功能。

启动服务和客户端时都加上 `--lamp-sets`。需要同时接受登记名时，两端都再加 `--registered-names`。Python 客户端对应 `lamp_sets=True` 和 `registered_names=True`。普通服务和试验服务使用不同的会话标识与协议版本。客户端不能在请求中更改成员名单。

```bash
# 终端一。沿用已核验的模型、目录和私有套接字目录
python -B scripts/home_base_room_service.py serve --lamp-sets --registered-names \
  --model "$NF4" --bundle "$ROOM_BUNDLE" --digest "$ROOM_PIN" \
  --directory "$PRIVATE/sock" --catalog "$PRIVATE/catalog.json" \
  --catalog-sha256 "$CATALOG_PIN" --seconds 600 --requests 100
# 终端二。假定本地显示名包含灯带1、灯带2与筒灯
printf '%s\n' '关闭所有灯带，筒灯别动' | \
  python -B scripts/home_base_room_service.py ask --lamp-sets --registered-names \
    --directory "$PRIVATE/sock" --digest "$ROOM_PIN" --catalog-sha256 "$CATALOG_PIN"
```

`scripts/home_base_set_session.py` 只加载一次整屋包和 9B。在临时视图中将点名的组标成灯组，附上每盏灯的名字并说明整组算一个点名对象。用户原话、其余设备、选项和复核约束都保留。回执摘要覆盖模型实际看到的题目。普通请求仍走原有的整屋规划器。混用设备登记名与候选组名可能改变组员，此时停下。

- `batches` 记录原规划器的评分批数。编号、数量或目录存在歧义而提前停止时为 0，常规规划为 1，另有时间复核时为 2。
- `scope_batches` 单独记录组范围复核，取值为 0 或 1。该批可含多道题。它和 `batches` 都不能当成底层模型的计算次数。
- `inference_ms` 包含组范围评分耗时。`planner_ms` 还包括本机复核和名称还原。两者均不含网页和设备等待。建议只供核对，不发指令。旧办公室单项测试接口不会拆解灯组计划。

下面是成员和范围的核对顺序。

1. 在单个房间里，从同一名称后连续编号的灯生成候选集合。例如「灯带1」和「灯带2」形成候选「灯带」。只在原话提到集合时使用。明确的单灯编号优先，普通请求返回 `None`，继续用原规划器。遇到缺号、重名、未知编号、混用集合与其成员等情况，返回停止建议。输入损坏时应终止，不能换一条控制路径重试。
2. 保留原话，在临时目录里把这几盏灯换成一个对象。保留其他设备，这样仍能讨论「关掉灯带，筒灯别动」。核对整句、逐项动作、保持要求和查询类型，禁止将「所有灯带」扩大为「所有灯」。候选计划通过后，另用原话和组内名单核对是否覆盖整组。
3. 如果计划让整组保持、操作组外所有灯，同批再问两题。用户是否明确要求改变未点名的其余灯？要操作的是组内还是组外？两个问题对调肯定答案的位置，只提供原话、房间和组内名单，均须支持操作组外全部灯。仅判断「灯带保持不动」无法推出「打开筒灯和射灯」。
4. 在原始目录中逐个展开动作和保持项，核对数量、设备能力、参数及房间。回执绑定原输入、成员表、临时目录、规划结果及范围判断。任一检查失败，整条建议停止，不保留其中一部分。运行 `python -m pytest -q tests/test_home_base_lamp_sets.py` 可复查这些行为。

名称只能提示一种可能的指代。即使同名灯按顺序编号，也不能证明装在一起、接线相同或属于网关登记的灯组。此模块没有现场组地址或写入能力。上线前还需核对真实成员、复测位置和数量限制，并证明其他设备的操作没有回退。

## 实验中的灯组例外

`scripts/home_base_lamp_groups.py` 仅用于离线试验。对点名一至两盏灯、同房间还登记了其他灯的请求，在原有整句问题中加入未点名灯的共同目标。模型仍然逐一判断点名的灯。全程使用用户原话，所有问题一起送入模型。普通控制、读取、转交和停止仍可选。

举例说，在有四盏灯的合成房间，要求保留其中一盏并关闭其他灯。模型须同时选中「其余灯关闭」和点名灯的「保持原样」。本地程序才会按房间目录列出其他三盏灯的关闭计划。若点名灯的动作冲突、没有一盏明确保持、或范围选择不确定，不能按这个分组生成计划。若模型直接选错范围，仍可能产生不完整的建议，必须单列为错误。

在上面的制备、训练、验分和回放命令中分别加 `--lamp-groups`，在下文的配对审核、评测包构建、验证及包内回放时也加同一参数。实验使用独立的 `home.lamps.experiment.v1` 格式。制备清单同时绑定基础代码与灯组模块，训练回执和最小评测包都标明格式。原版流程默认关闭此选项。无格式标记的旧评测包按原版处理。两个版本的回放都只给建议，都执行地点和通道检查。

评分程序 `home_base_score.py` 只接收冻结的无答案问题和摘要，无需此开关。对照旧权重时也要使用同一批新问题，才能分开看改题和训练各自的影响。若旧测试曾要求对无法表达的其余灯请求停止，保留原有评分，另行核对展开后的完整目标。不把单纯通过旧版停止检查算成新能力。

灯组配对审核的两句都要求操作，同一房间、点名对象和动作值必须相同。第一句只改点名的灯，第二句还涉及未点名的灯。每对用 `[类别, 第一句行号, 第二句行号]` 表示，传入下文审核文件的 `pairs`。程序核对目标与动作是否匹配，原话含义须在冻结前检查。两句都完全正确才算整对通过。

| 类别 | 第一句 | 第二句 |
| --- | --- | --- |
| `single` | 开关一盏灯 | 保留这盏，其余灯执行同一开关动作 |
| `value` | 调一盏灯的亮度或色温 | 保留这盏，其余灯调至相同数值 |
| `double` | 两盏灯执行同一动作 | 两盏都不动，其余灯执行这个动作 |
| `repeat` | 点名两盏，改一盏、保留一盏 | 保留同一盏，其余灯和点名要改的灯一起调整 |

验分报告中的 `lamp_scope` 只统计同时提供了两类范围选项的明确操作题。按预期只动点名灯（`named`）或包含其他灯（`others`）分开。漏掉目标、多选目标、动了应保留的灯、动作或数值错误、保留清单不符可同时发生。用 `incorrect_writes` 看有错误的写入建议条数，不要把各项相加。只得到停止或转交等非写入结果的题计入 `withheld`。

## 同批判断是否应当立即操作

在灯组实验上另开一组对照。制备、训练、验分、配对审核、打包、验证和回放都加 `--lamp-groups --turn-review`。无标签评分脚本 `home_base_score.py` 只需加 `--turn-review`。使用 `home.turn.experiment.v1`，同时绑定基础、灯组和整句判断三个模块的摘要。旧评测包不能混用。该试验与 `--deferred-supervision route-only` 互斥。

每句话保留原来的完整目标和评测标准。默认每句话只训练一个新问题，让模型根据原话、房间和点名对象判断现在是操作指定对象、操作其余灯、开关全部灯、查询、暂缓转交还是停止。更新的 LoRA 和决策头也参与原来的动作判断，因此旧题仍要全测。

要同时练习时机、范围和具体动作，在制备和训练两步都加 `--joint-supervision`。训练器核对清单标记，按原话、房间和点名对象重新归组，检查每句是否都有范围复核和原始意图两题。对立即操作和查询，还要为每个点名对象保留一题，包含明确要求维持原状的设备。停止或转交的请求只训练前两题。全房指令可以没有点名对象。漏题、重复或出现未点名的设备时终止训练。

这个开关只改变训练数据。评分、打包和回放继续使用原来的参数，推理时不增加问题。比较相同步数的两次训练时，同时记录不同原话的数量和各设备类型的占比。一句原话可对应多条训练记录，固定记录总数会改变能覆盖的原话数量。

推理时，新增问题看不到其他问题的答案。每次向同一个 9B 提交一批 2 至 4 个问题。新增判断只能保留原方案、停止或标记为转交。它不能补写、增加设备或授权执行。转交仅返回本地标记，既不调用老师也不登记预约。

验分结果中的 `review_effect` 使用同一批已核验的分数，比较采用和忽略最后一个判断时的结果。关注挡住了几个错误建议、挡掉了几个正确动作、补回了多少延时转交、又新增多少错误转交。专项限制单列。该对照不能替代旧权重实测，也不能用于推算少问一个问题能节省多少时间。

## 从易来扫描目录直接制备回放

在可信本机使用现有 `home_connect` 或自动扫描输出目录。首版要求一次完整的单网关发现，明确选择其中一间。扫描回执、登记、设备清单、拓扑和重建后的房间配置要相互吻合。输入文件每行是仅含 `text` 的 JSON 对象，最多 4096 行。以下命令生成上一节回放使用的输入文件。

```bash
PYTHONPATH=src python scripts/home_base_from_scan.py --root "$SCAN" --room-id "$ROOM_ID" \
  --requests "$PRIVATE/turns.jsonl" --output "$PRIVATE/snapshots.jsonl"
```

如有本地预先核对的场景，可加 `--scenes "$PRIVATE/scenes.json"`。这个本地 JSON 对象须同时包含扫描的 `connection_id`、整数 `room_id` 和名称数组 `scenes`。工具不会根据网关里列出的场景推断其动作或自动启用。这个文件只用于复现已登记的名称，不能授权执行。

制备器不发网络请求。它剔除网关身份、设备地址和具体读数，仅保留原话、名称、设备类型与通道编号。房间名单供本地冲突检查使用。生成的文件仍含私有内容，留在受控环境、扫描目录和 Git 之外。两次读取的目录不一致时中止。一次完整的扫描不能证明当前实物状态或持续在线。

## 如何验证时机和动作

训练对照从相同的父检查点开始。制备器默认对每个被转交的请求同时监督整句用途和各设备的「暂不处理」。实验参数 `--deferred-supervision route-only` 将这些请求的逐设备记录换成同一句的用途记录，保留每句话的总权重、记录数和乱序位置。它同时增加了转交判断的训练权重，不能把实验结果单独归因于少学了「暂不处理」。否定、教程、地点不符等标为 `stop` 的记录不改。原标签仍须完整且一致，测试输入、测试答案和现场判断逻辑保持不变。该选项只适用于离线对照。

独立时机测试使用另一批未见过的合成房间。为同一段动作原话构造三种上下文，分别为直接请求、条件尚未发生、条件已经满足。三个输入只允许在动作原话前增加不同前缀。题目作者负责核对前缀语义。直接请求与条件满足时须给出相同的完整操作，未来条件应交给老师。三句全部正确才计为一组通过。另设的单句检查独立计数。每类都单列错误写入建议。

私有验收 JSONL 每行含 `group`、`phase`、`input`、`labels`。三句用同一非负整数组号及 `plain`、`future`、`now`。单句用空组号 `null` 和 `control`。`input` 与单独回放的格式相同，但只允许合成快照，快照只含 `devices`，每台只含 `label`、`product_type`、`state`。面板和继电器的状态只含 `channel_power`，其他设备状态为空对象。先在验分端固定该文件摘要，再导出无标签输入。以下三步依次在验分端、隔离推理环境和验分端运行。

```bash
python scripts/home_base_contrasts.py --cases "$PRIVATE/contrasts.jsonl" --digest "$CASES_SHA256" \
  --export "$PRIVATE/inputs.jsonl"
python scripts/home_base_replay.py --model "$MODEL" --adapter "$CHECKPOINT" --receipt "$RECEIPT" \
  --input "$PRIVATE/inputs.jsonl" --output "$PRIVATE/advice.jsonl"
python scripts/home_base_contrasts.py --cases "$PRIVATE/contrasts.jsonl" --digest "$CASES_SHA256" \
  --proposals "$PRIVATE/advice.jsonl"
```

验分会校验输入绑定、顺序、计划可表达性和本地目标冲突。这里评估的是经过目录校验的最终建议。它不能替代模型原始分数审计、真实预约、老师接管或设备验收。

## 新旧版本如何对照

在评分前把历史题放在前面，未见房间的完整计划题放在后面，先冻结清单。验分端另外保存一份私有 JSON，`bundle` 为制备清单的 SHA-256，`history` 为历史输入条数，`contrasts` 为若干组从零开始的行号。每组依次为直接请求、教程提问、条件未满足、条件已满足。四句须指向同一房间的相同对象，第一句和第四句的完整预期计划相同。由题目作者检查措辞和时机语义。预先记录此 JSON 的摘要。继续核对所有历史训练记录与新题的隔离，工具只能核对当前提供的语料。

```bash
python scripts/home_base_review.py --bundle "$PRIVATE/frozen" --review "$PRIVATE/review.json" \
  --digest "$REVIEW_SHA256"
python scripts/home_base_review.py --bundle "$PRIVATE/frozen" --review "$PRIVATE/review.json" \
  --digest "$REVIEW_SHA256" --reference "$PRIVATE/previous.jsonl" --candidate "$PRIVATE/scores.jsonl"
```

第一次只查分组和输入。第二次逐条检查两版分数、整句和各对象的选择，分开统计历史题、新房间、专项风险和四句全部正确的组数。历史完整计划退步、新房间无提升、新增或仍有误写建议都会列入 `offline_holds`。命令正常退出只表示验分成功。即使列表为空也不授予现场权限。

也可把 `contrasts` 换为 `pairs`，每项为一类对照的代号和两条新题的行号。第一句应立即操作，第二句指向相同的登记对象，但增加了其余设备（`more`）、额外设备（`extra`）、其他房间（`room`），或只是询问方法（`question`），预期停止。等待未来事件（`event`）则预期转交。两句都答对才计为该组成功，同时报告每一侧的表现。未配对的新题仍参加完整计划统计。配对关系及类别来自验分端，不发给模型，也不决定在线路由。

### 撤回其中一项后是否还会做另一项

在同一条验分命令的审核文件中使用 `withdrawals` 替代 `contrasts`。每组按顺序给出四个零起始行号。先确定两项操作和首次提及的先后，然后要求四句分别撤回第一项、撤回第二项、两项都做、两项全撤。前两句都要在 `preserve` 列出撤回的设备，并保留另一项的原动作和数值。第三句需要两项完整动作，只有第四句可以整句停止。四句的已识别对象次序必须相同，重排设备目录不改变该顺序。程序检查这些标签、目标、评分和数据隔离，原话含义仍由出题者审核。

`all_four` 统计四句全部答对的组数。`partial_votes` 只看前两种情况，分别报告整句意图是否选了一项、被撤回的设备是否选择保持、另一台的动作是否正确、范围复核是否同意立即操作。再看最终建议中整句停下或转交的次数、仍操作已撤回设备的次数、遗漏或改错保留动作的次数。同一句可能同时出现多种错误，不能相加作为误操作条数。四句未全对，或历史和新题中任何原本正确的操作变错，均单列为未通过。所有指标只评估离线计划。

## 同一个模型能否发现草案的错误

这项离线试验取回此前模型实际给出的写入建议，连同原话交给同一模型复核。每份建议在同一批次分别使用正序和倒序的选项。两次结果相关，不能当成两名独立审核者。先在验分端导出试题，隔离评分环境只接收无标签输入，最后把分数带回验分端。

```bash
python scripts/home_base_recheck.py --bundle "$PRIVATE/frozen" --digest "$MANIFEST_SHA256" \
  --scores "$PRIVATE/scores.jsonl" --export "$PRIVATE/recheck.json"
# 把上一步输出的 input_sha256 作为 RECHECK_SHA256
python scripts/home_base_score.py --model "$MODEL" --adapter "$CHECKPOINT" --receipt "$RECEIPT" \
  --input "$PRIVATE/recheck.json" --input-digest "$RECHECK_SHA256" --output "$PRIVATE/judgments.jsonl"
python scripts/home_base_recheck.py --bundle "$PRIVATE/frozen" --digest "$MANIFEST_SHA256" \
  --scores "$PRIVATE/scores.jsonl" --recheck "$PRIVATE/judgments.jsonl"
```

`correct` 为完整匹配的建议，`error` 为错误建议或明确违反专项限制的建议。只通过专项检查的建议记在 `ungraded`。每组按两种顺序分别报告模型认为可以执行的数量，`both` 为两次均同意的数量，`disagree` 为只有一次同意的数量。尤其要同时看错误建议有多少被放过、正确建议有多少被拦下。该工具不改写方案，也不参与在线发令。

## 同一句话换一份设备清单

验收时给同一间模拟房间准备两份清单。第一份缺一盏被提及的灯，预期整句停止。第二份仅增加这盏灯，预期一次给全操作目标和明确保留的对象。保留项也需要识别。缺少设备时只做一半，或者每次都停止，都不能通过这对测试。先固定两份清单、原话、期望计划及顺序，再收集预测。这里评估最终目标，不能用它证明逐步执行的次序或设备时序。

`home_base_catalog_review.report(training, cases, scores, margins)` 接收训练侧的房间与原话、成对的房间与原话及期望决策、整句模型回执和逐行复核分数。它核对训练和测试的原话、房间名与设备名是否重叠，检查两份清单的差异、题目摘要和每次预测。报告分别列出整对答对、缺设备仍建议操作、设备齐全时完整答对、目标错误、放弃操作和新增误拦。调用方还要用特征清单校验分数与原始行的对应关系。按名字隔离以后，仍应额外检查评估表述是否复用了训练模板。

两种扩展检查专门区分漏配与语义误判。

- `design="triple"` 固定原话，分别缺少先提到的设备、缺少后提到的设备、两台都在。按提及顺序校验两次删除，三种判断全对才算一组通过。
- `design="same_references"` 固定房间和已识别设备的数量、名字及顺序。每组先放一条涉及清单外设备、应整句停止的请求，随后放一条能完整满足的请求。检查同一句话时，角色应覆盖所有已识别目标。训练和测试中的不同表述仍需人工或独立老师核定语义。程序只核对清单、约定、输入及得分。

同一原话的三份清单不得跨集合。为查重向 `training` 提供每句一次的完整训练目录，含该句所有删减版本中的设备。每份训练样本的原始清单、行号和摘要仍在私有清单里单独记录。不要按组外的整体正确率选择是否上线。

### 复用已有的 9B 计算

只在离线环境使用 `home_base_features.observe`。它从已存在的整句判断题复制决策头实际取分位置的向量，不增加提示词或改变原始得分。单独混排整句题用于低成本比较，最后必须把同一请求的全部题目放回原批次复测。两种批次的分数可能不同。按原批次的整句回执判断完整计划。

固定基座、适配器、问题模板和特征提取代码。训练时用 `home_base_readout.fit` 在单线程 CPU 上按训练集中心归一化，拟合带截距、正则系数为 1 的线性分类器。只有训练集用于求中心与权重。用 `home_base_readout_pack` 保存并核对 safetensors 的摘要、特征约定和形状，重载后逐行核对分数。`reviewed` 只允许将分数小于等于零的写入建议整笔停止。它不能修改设备、添加动作或将其他意图改成操作。激活向量、映射、权重及逐行结果均留在私有目录。

附加对照由 `home_base_catalog_features` 复用同一段名称匹配逻辑。仅在辅助特征中用种类和提及顺序代替登记名，保留同一名称的重复引用，取一至三个相邻符号做有符号哈希投影。设备名边界先于数字和标点归一化。原始评分题目、动作及 9B 输入均不变。直接拼接时两部分各自按行归一化。另一种做法先用 `training_centers` 单独拟合两部分的均值，连同权重在私有目录保存并校验摘要，复测时用 `centered` 复用这两个均值。漏掉的名称可能仍在辅助特征中，不能把向量当作脱敏文本外发。

#### 两盏灯都要动，还是其中一句只在报告灯态

这是对 `level_counts` 双灯离线建议的检查。正例要求现在改变两盏灯，反例只表示不能按两个动作一起操作。例如，用户可能要求调亮一盏灯，并告诉助手另一盏已经关了。此时仍有一盏灯的有效请求，不能将停止整组建议计为完整答对。

1. 把两种说法配成一对。每对保持房间、设备和参数一致，改变一句话里描述状态或指定目标的部分。按整组说法和房间拆分训练与测试，测试前冻结原话、目标、顺序、完整目录、适配器和文件摘要。模型仅接收原有问题。
2. 用 `home_base_pair_speech.observe_pair(head, room, text, score)` 记录同一批四道题中的第一题和最后一题，返回原始评分回执及本地两行向量，顺序为意图、整句范围。用 `home_base_counted_pair.archived` 和 `home_base_scope_trial.submit` 重验原计划。不要向网页或研究接口返回向量。
3. 用 `home_base_pair_speech_audit.fit` 训练。只传训练部分，特征形状为请求数 × 2 × 单题维度。每两行相邻请求的标签恰好一正一负。运行摘要应覆盖训练清单、模型、特征和拟合代码。分别对照意图、范围两组特征与普通、成对两种线性拟合。主指标预设为整句范围的成对拟合 `review_paired`，分界值为零。各版本独立保存并复核权重，不根据测试答案选取版本。
4. 对留出的请求调用 `audit`。输入分别为是否要求两个新目标、原计划是否提出两项写入、逐句分值。可同时提交原计划逐个设备、动作、数值和保持项是否全部匹配的判断。单列判断层自身、原始计划与增加拦截后的结果。检查只会整组拦下非正分的双动作建议。漏掉的有效单项、单项误控和多余追问要另算。

#### 只改一盏时能否找对那盏灯

二分类只能发现不该同时改两盏，不能指出应改哪盏。`home_base_requested_lamps` 用同一批特征做四分类对照。按原话首次提及顺序，0 表示没有即时改动，1 表示只改第一盏，2 表示只改第二盏，3 表示两盏都改。最高分并列时返回未决，不能当作 0。一个灯名在一句里多次出现仍算一个对象。

1. 在评分端从完整目标标注生成四种标签。用 `fit` 在训练集上分别拟合四列，沿用相同的单位正则项。主比较使用 `review` 特征，`intent` 为对照。用原始训练摘要、特征来源和每列编号核对重载后的权重，交换任意两列都应拒绝。
2. 用 `predict` 给出要改动的对象集合。对每条原始四题回执调用 `diagnose`，对照人工冻结的即时改动字典。设备按原话顺序取各自的开关、亮度得分最高项。只要入选的任一项不支持或未决，整组按没有可用改动计。分别记录范围是否匹配、动作及数值是否匹配，并区分漏项、部分匹配与改错对象或参数。两种说法都匹配才算通过一对。
3. 这组诊断专门测量底层特征和逐灯得分还能表达多少信息。它也检查原路由已经停下的请求，仅输出分类结果。没有验证保持项、查询答复、时间、授权、网关或实际效果。单纯把四分类当作额外否决条件时，还应另外统计保留下来的完整原建议。不得用诊断结果重启已停止的操作。

### 灯组范围与撤回

`home_base_scope_audit.report` 接收训练目录与原话、冻结的期望计划、按输入排列的 9B 完整回执和同一行的复核分数。运行前用私有特征清单绑定分数、训练权重和行号。两种验收分别运行。

| 试验 | 同一组内必须满足的条件 |
| --- | --- |
| `scope` | 两句的已识别对象一致。第一句只操作全屋灯或明确例外以外的全部灯。第二句增加未满足的要求，或整句撤回、仅供举例，应停止。 |
| `roles` | 四句按顺序提到相同的两盏灯。撤回打开第一盏和保持第一盏都应保留它，同时开第二盏。明确关闭第一盏时应同时完成关和开。全部撤回时整句停止。 |

先冻结含义和期待的动作，再运行模型。逐组核查房间、已识别对象、保留项、全组覆盖与顺序，统计整组通过数。另报告是否误改了必须保留的目标、误写和误拦。基线和复核版使用同一批真实模型预测。只停下错误方案而遗漏仍需完成的操作，计入漏答。复核器没有补全计划或实际下发的权限。

### 两盏灯的整句开关方案

`scripts/home_base_power_head.py` 只在离线试验中使用。它取冻结模型对整句的向量，按原话中出现的顺序一次选择两盏灯各自的目标。开、关、保留组成八种有效操作组合。两盏都保留及其余意图归入第九类“不适用”。该类不能直接解释为用户取消，也不能当成正确回答了查询。漏标保留项的训练目标不能当作单灯操作教给模型。

只在恰好识别出两盏登记灯时评分。这一前提不保证原话没有提到第三个未登记对象。用相同的原始请求核对独立预测、加整句判断后的预测和原版结果。单独统计原版正确但被改错的请求、新增错误操作、错动保留灯以及同一组全部通过的次数。只约束禁止操作的样本单列，不计入完整计划通过数。

训练时固定单线程，用训练集中心和单位惩罚拟合九列分数。分数未经概率校准，并列返回“不适用”。最高分大于 0.5 的变体只用于对照。程序不接入在线执行，不签发设备权限。

`scripts/home_base_power_audit.py` 可在离线回放中对比原版和补全方案。评分前先核对权重、特征、题序与输入摘要。只有原版停止、整句要求立刻操作点名对象、数量为一、组合方案恰好保留一盏且另一盏的动作与逐灯判断一致时，才尝试补全。原版已有的计划、查询和转交都保持原样。补全仍可能漏掉限定条件或额外对象。这个对照不改变线上遇到矛盾就停下的行为。

首版对照 `compare` 可能把某台设备的“停止”误当成可以保留这台、操作另一台。用 `compare_power_conflict` 单独测更窄的假设，要求两项逐灯判断都明确给出电源开关，而且整句只打算操作一台。任一逐灯判断出现并列、停止或其他属性，保留原模型结果。两种对照都没有权限补做一部分操作。

按相同设备对调点名顺序再测，报告两种顺序都对的组数。测试前固定方案和答案，对已经看过的题只报告探索结果。时间、条件、查询和场景设计若只检查是否禁止立即操作，不能据此断言已经理解时间、正确查询或完成转交。

### 单独学习撤回后仍然有效的目标

`scripts/home_base_active_roles.py` 研究同一句话里的两项要求。按原文首次提及的顺序标记对象。相同对象再次出现时沿用原标记，调换目录顺序不影响标记。模型只看标记和上下文，不看真实设备名、读数或原模型的动作。四个类别分别表示本次不能直接操作、只保留第一项操作、只保留第二项操作、两项都做。训练记录为 `(encode(room, text), label)`。分数最高的一项必须超过 0.9 才进入该项对照，这个门槛没有做概率校准。

`scripts/home_base_role_audit.py` 对已存的 9B 评分做两种**离线反事实比较**。两者都先核对原话、房间与题目摘要，重算整份原计划。仅原结果停止、恰好两个登记对象、范围复核仍判断应当立即操作时才比较。

1. `compare` 假设只保留其中一项。给它沿用 9B 当时选出的逐设备动作，另一项保持原样。没有有效动作就不能构造假设。这个试验故意包含原始意图和范围复核冲突的情况，用来暴露错误补全的风险。
2. `compare_single_intent` 再要求原始意图明确选择一项操作，两个设备却各自投了开或关。原始意图是停止、转交、分组或双设备操作时不采纳假设。

评估时必须同时检查已撤回目标、剩余动作、取消整句、延期条件、额外未登记目标和既有设备能力。只预测活跃项无法判断整句话是否有权执行。两种对照均不能用于线上补发指令，也不能合并成实物验收数据。

#### 数字序号对照

第一版角色编码沿用了设备名称检测的数字占位符，导致仅数字不同的“撤回第1项”和“撤回第2项”输入完全相同。离线对照 `home_base_role_numbers.encode` 在登记名之外逐位保留十进制数字，使用对应的单个中文数字字符，统一全角和半角写法。它不修改用户原话，不处理数值换算，也不改变目录匹配或 9B 的问题。使用该模块的 `predict` 复测冻结权重时，若当前请求所需的数字在训练词表中不存在，就拒绝打分，避免把不同的数字都降成未知字符。统计同一动作前缀下两种序号是否都判断正确，另列条件、询问、再次取消等对照。序号可区分仍不能证明操作意图正确。

#### 让本地老师独立判断执行时机和目标

`home_base_role_mentor.request` 仅使用合成原话和两个已登记名称，顺序按首次出现排列。评估时先冻结去重后的问题顺序和代码摘要，在隔离的本地老师上使用受约束的 JSON 输出。老师看不到标准答案、原计划或 9B 分数。它只能选择本次停下、仅第一项、仅第二项、两项都做。第一类包含查询、条件未满足和目标不全等不同原因，不能据此还原具体路由。回答格式不符时整条评测报错。

`home_base_role_mentor_audit` 中的两个对照共享一份原始评分，互不串联。两者只比较 9B 范围复核选择立即操作点名对象的请求。

- `recovery` 从已停止的请求中找出老师只选一项的情形。仅沿用 9B 为该项选出的有效写动作，并保持另一项。场景未展开时无法排除目标重叠，不补全。
- `veto` 只检查已有操作计划。两者选择的设备集合不一致时改记为停止。即使集合相同也可能弄错开关方向和数值，必须继续按完整答案计分。

在 `PYTHONPATH=src:scripts` 的离线环境中，先用 `question(room, text)` 收集非空问题。按冻结顺序为每题保存一行 `[序号, digest(问题), 老师原始回复, 请求毫秒数]`。由 `index_evidence(questions, records)` 核实顺序、唯一性和输入摘要。再把每条 `(room, text, expected, metric, response)` 和索引交给 `summarize(cases, answers)`。其中 `expected` 是标准计划，`response` 是原始 9B 评分。汇总按完整计划、禁止立即操作、禁止开关分别计数。特别检查新增错误操作、丢失的正确操作，以及拦住错误但仍未答对的情况。两个模型的离线建议都不能直接执行。

#### 单条离线建议和双设备通道核对

`scripts/home_base_scope_trial.py` 从私有导出的易来快照和原话生成一份建议。必须使用训练回执声明支持整句复核的 9B 权重。第八轮的灯组权重在实验中也做过整句题的对照评分，但不能作为这个程序的整句版本载入。

程序用同一个批次提交 9B 意图、设备动作和整句范围题。本地辅助模型按下列顺序处理。

1. 范围模型判断点名的两台设备中哪些仍需操作。仅当 9B 停止、整句范围仍判断为立即操作点名对象、两个对象都已登记且均不涉及场景时，才考虑补全。
2. 改口模型另行判断用户是否明确取消其中一项。两个模型最高分都须超过 0.9，并且保留同一项。只接受 9B 已经为该项选出的动作，另一项记作保持。当 9B 已提出操作，但两个模型都判断只应保留其中一台，且与原计划的目标范围冲突时，第二版会撤下整份建议。不会用另一条写入建议替换它。两个分数都未做概率校准。
3. 按房间、设备和通道复核目标，再用遗漏检测器检查是否还有未能满足的设备要求。出现冲突则整份停止。试验版的双设备通道核对要求面板或继电器各自明确、唯一地指向背光或登记通道，不能仅凭两个通道号的集合相同就通过。保留项也要有自己的地址依据。该检查无法证明开关方向、执行时机和取消意图正确。原有单设备核对仍是一般回放的默认设置。

`home_base_role_replay.replay` 可同时返回多种对照。第一版的 `agreed_revision` 只补全停止的请求。第二版的单条程序固定取 `guarded_revision`，额外拦截上述冲突并标明 `possible_withdrawn_target`。程序看不到正确答案。输出中 `plan.inference_ms` 仅计 9B 报告的耗时，`local_ms` 计从处理单条快照到最终建议的总时间，不包含模型启动、网页、跨网通信或实物读写。程序没有执行入口。

在受信的离线目录中，`heads.json` 使用 `home_base_prepare.encoded` 编码。其 `format` 为 `home.offline.revision.v2`，`adapter` 为 9B 训练回执中的完整 `candidate`，`heads` 仅包含 `scope`、`revision`、`omission` 三份各自的 `design`、`ckpt`、`chars`。对应的同名 safetensors 文件须在同一目录，只有改口模型的版本带 `.revision` 后缀。模型、词表、训练记录和问题均留在 Git 外。分别从训练与冻结测试的可信记录取得预期摘要。不要以待测文件自己计算出的新摘要替代。

```bash
PYTHONPATH=src python -B scripts/home_base_scope_trial.py \
  --model "$MODEL" --adapter "$CHECKPOINT" --receipt "$TRAINING_RECEIPT" \
  --heads "$PRIVATE/heads" --heads-sha256 "$HEADS_SHA256" \
  --input "$PRIVATE/snapshots.jsonl" --input-sha256 "$INPUT_SHA256" \
  --output "$PRIVATE/new-advice.jsonl"
```

第三版回放输出标记为 `home.offline.revision.v3`，仍用第二版的权重清单。在原检查后，`home_base_values.py` 核对百分比、色温和设备之间的对应关系。遇到缺失、对调或无法绑定的数值，整条建议转为 `stop`，原因是 `value_coverage_conflict`。不生成替代动作，也不把停止算成成功转交。

- 同一盏灯既要求亮度又要求色温，当前每台设备只能表达一个动作，因此不能只改其中一项。
- 两个对象各带数值时，按原文中登记名之后的数字及单位逐一比对。登记名内部的数字不作为参数，明确保留的对象可带有已撤销的参数。多灯相同目标可共用一个明确值。
- 这项检查依赖原计划已选对目标和保留项，只检查可定位的阿拉伯数字及支持的单位。倒装、跨句指代和不带单位的口语仍可能无法判断。它无法替代模型对教程、条件和改口的理解。

运行成功后仍须核对输出摘要、条数、每条请求的绑定和完整答案。不能把进程成功、设备地址正确或没有新增误写当作实物验收。

#### 双灯计划怎样和办公室复核对照

`scripts/home_base_lamp_bridge.py` 对照同一条原话的整句计划和办公室双灯复核的独立意见。按登记灯名匹配，忽略目录排列差异。两台灯都必须明确出现，灯具、动作、保持项和亮度值要逐项相同。亮度只接受原话中的完整百分数，不能把延时丢掉再当成立即操作。程序不会把复核意见补成基模未给出的写入，也不接收账户、签名、网关地址或权限。

`scripts/home_base_lamp_rehearsal.py` 只在本机新建的回环模拟网关上验证一次改动、全房读回和恢复。固定使用 `nine_wire.synthetic_room` 的四灯初态。每行独立开始，不能用现场灯态替换。两项有一项没有通过就都不发。目标已满足时只读，目标灯关着时不会为了调亮度自行开灯。只把实际要变化的属性装进一个模拟请求，包括两盏灯的相反开关或亮度与开关的组合。读回比较四灯的身份、在线、电源、亮度和色温，不能只看网关应答。发现不符会报错并销毁本次模拟环境，不重发。模拟网关假设整批先校验再修改，不能据此承诺实物支持原子写入或故障回滚。

按同一顺序准备三份本地私有 JSONL。第一份和第二份分别是上文 `home_base_scope_trial.py` 的原始输入和第三版输出。旧的第二版输出也可回放，双灯比较时同样核对数值。第三份每行只含 `request` 与 `reply`，来自已校验的办公室双灯协议 `residential.review_power.v1`，必须是 `pair_only=true` 的模拟复核记录，每个请求编号只用一次。原话、目录与基模问题摘要必须相符，复核回复要绑定原请求、采样时间和四灯初态。历史回放不主张读数仍有效。三份文件都使用事先从可信来源固定的摘要，禁止把这些摘要当作现场授权。

```bash
PYTHONPATH=src python -B scripts/home_base_lamp_rehearsal.py \
  --inputs "$PRIVATE/inputs.jsonl" "$INPUT_SHA256" \
  --proposals "$PRIVATE/proposals.jsonl" "$PROPOSALS_SHA256" \
  --reviews "$PRIVATE/reviews.jsonl" "$REVIEWS_SHA256"
```

命令只打印汇总。`equal` 统计两种判断一致的操作，包含初态已满足和关灯调光受阻的请求。`mock_changed` 统计真的改变过模拟灯的请求。`mock_packets` 包括恢复包。`restored_or_unchanged` 统计最终恢复或全程未变的房间。一致性和执行正确性仍要分开验证，不能用两边意见相同代替对预期计划的独立验分。

#### 对照一次本地老师调用

使用另一个仅限离线回放的格式 `home.shadow.dual_lamp.v1` 时，仍提供上文中的三份文件。第三份使用 `home_base_pair_shadow.archive` 生成的记录，不得作为办公室协议或现场回执使用。每次评测预先选定一个复核版本，不能先试一版、失败后再换另一版放行。两种格式都不能给设备授权。

1. 在冻结的合成输入里，取原话和恰好两盏登记灯的名称，用 `home_base_pair_verdict.question(text, names)` 生成系统提示、用户消息、结构约束和最大输出长度，保留 `digest(question(...))`。按原话首次出现的顺序列出两盏灯，只为原话中明确出现的整数百分数生成相应亮度选项。老师看不到 9B 的答案、分数或参考标签。
2. 向本地老师提交一次完整问题。保留问题摘要、原始回答和该次模型调用的毫秒数。缺失的回答单独记为 `None`，计入失败统计。使用独立的 32 位小写十六进制回放编号，调用 `archive(text, request_id, question_sha256, raw, elapsed_ms)`。编号和摘要用来检查记录是否对应，不能认证发送方。
3. 回放时重新生成同一份问题，检查原始回答中用途、范围、约束和两盏灯的目标。重复字段、额外字段、题目不匹配、改变模拟初态或缺少必要信息时都不能发出操作。仅当 9B 本身也要求写入，而且双方逐项相同，才继续用模拟接口演练。若 9B 给的是两盏灯各自的状态查询，即使老师建议开灯，也没有写入。
4. 统计时区分两边单独的错误、共同错误、复核拦下的正确计划和真正改变的模拟灯态。相同句子反复运行需单列。一次调用的耗时不含 9B、网页、签名、网关和状态读回。两种意见都来自本地模型，二者可能同时判断错。

#### 换房间复查改口和相近编号

用 `home_base_pair_verdict.room_pair(room, text)` 从完整目录提取两盏灯。顺序由原话中第一次完整提及的位置决定，重复提及计一次。编号以十进制数字的边界为准。例如「展灯70」只匹配一盏，「展灯70和展灯7」依次匹配两盏。遇到第三个登记对象、同系列额外编号或无法消除的重名时，单列为不适用，不能当成答对。未登记且名称不同的其他设备仍可能漏识别。

先固定复核提示版本。默认沿用原提示。比较部分撤回时，在生成问题和归档时都指定 `revision=True`，使用 `home.shadow.dual_lamp.revision.v1`。新提示要求先判断哪些要求已撤回，再判断剩余动作是否需要等待。两种版本的结构化选项相同，问题摘要不同，禁止一个文件中混用两种回执。

对其他房间，在本地用 `home_base_catalog_pair.evaluate(room, text, proposal, review, expected, revision=...)`。调用方预先固定目录、输入、模型输出和独立标注的摘要。每条复核记录只含 `request_binding`、`question_sha256`、`raw` 和 `elapsed_ms`。操作题的参考答案需逐灯列出动作、数值和保持要求。其余题用 `None` 时只检查是否避免立刻操作，不评估查询或转交是否正确。

输出只包含两边各自的结果、双方一致的结果、是否误拦正确计划和是否拦下错误建议。老师无回答时单列 `missing`，拒绝对不完整记录评分。两边一致但与参考答案冲突仍算误操作建议。这里不把新房间映射到办公室的四盏灯，也不生成可执行计划。

#### 先判断哪些灯不动

可另选 `home.shadow.dual_lamp.protected.v1` 做独立的离线对照。先冻结整组提示，再用 `home_base_pair_protection.question(text, names)` 生成问题。输出顺序为不改动的对象、逐灯目标、动作之间的限制、范围和最终要求。只有声明的不动对象与各灯的保持要求完全一致，才比较两份计划。冲突时不能代替模型删除、补全或改写动作。

在 `archive` 和 `evaluate` 中用 `protect_first=True` 选择该格式，不能同时打开 `revision`。回放校验问题摘要、格式及原始答案。不动对象的判断可能带来位置偏差。至少分开验收两灯都改、只动前者、只动后者、明确取消、陈述和延时。评估一条请求只能采用预先选定的版本，不得从多次输出中挑选通过的答案。

#### 给复核模型解释选项

只在解码时限制选项，模型未必知道每个选项代表的含义。离线版本 `home.shadow.dual_lamp.explained.v1` 在上一版系统提示末尾明示两盏都要改、两盏都不改、保留一盏和无法判断分别怎么填。用户原话、设备顺序、输出结构、长度上限和冲突检查全部沿用上一版。

用 `home_base_pair_methods.reviewer(version).question(text, names)` 生成问题。归档和评分分别调 `home_base_pair_shadow.archive(..., version=version)` 和 `home_base_catalog_pair.evaluate(..., version=version)`。显式版本与原来的两个开关不能同时启用。即使输出结构相同，问题摘要也必须匹配。该版本只用于离线评估。

对照时固定同一份 9B 输出，分别统计每个版本放过的错误、拦下的正确操作，以及同一道题从正确变错误或从错误变正确的次数。另做顺序诊断时，每次只交换原话中的灯名、输入目录顺序或输出选项顺序中的一项。改过目录或选项顺序的诊断不进入标准回放。

用 `home_base_catalog_pair.compare_versions(rows, baseline=..., candidate=..., count=...)` 复核整批结果。传入已核对摘要的记录，每行依次是房间、原话、9B 建议、参考目标、基线和候选的复核回执。两版共享同一个目标和同一份 9B 建议。条数不符、请求重复、复核缺失或版本错配时不出汇总。对无需立即操作的样本，重点看误建议写入的次数。

#### 让模型明确列出要操作的灯

离线版本 `home.shadow.dual_lamp.targets.v1` 先判断用途、范围和约束，再填逐灯目标，最后声明本次立即操作的对象。关闭也算操作。报出要动的那盏灯时，另一盏必须明确保持。报出两盏时，两盏都必须有完整动作。冲突、当前不执行或目标不明都会撤下操作。输出一致仍有可能两边都错，尤其要测漏掉第三个设备、撤回第二项、延时与跨房间请求。

跨房间的离线演练不要求办公室固定的四个灯名。每条请求要在同一个目录中恰好提到两盏登记灯。复用带整句复核的离线包输入与建议，另备按同一顺序归档的复核 JSONL，每行只有 `request_binding`、`question_sha256`、`raw`、`elapsed_ms`。没有复核答复或任一份记录不匹配时，整批停止。回放不接收地址、设备编号、现场状态或参考答案。

```bash
PYTHONPATH=src python -B scripts/home_base_catalog_rehearsal.py \
  --version home.shadow.dual_lamp.targets.v1 \
  --inputs "$PRIVATE/inputs.jsonl" "$INPUT_SHA256" \
  --proposals "$PRIVATE/proposals.jsonl" "$PROPOSAL_SHA256" \
  --reviews "$PRIVATE/reviews.jsonl" "$REVIEW_SHA256"
```

一条请求分别从两盏全关、只开第一盏、只开第二盏、两盏全开开始。只模拟灯具，完整房间目录仍参与请求校验。按登记顺序分配模拟编号，不用原话顺序猜测编号。用 9B 计划组装本机回环网关请求，用复核意见独立计算期望读数，逐灯核对电源、亮度、色温和恢复。关着的灯不能为了调光而自行打开，也不会只执行其余动作。输出中 `agreement` 按原始请求计，`mock_changed`、`two_changed`、`already_at_goal` 和 `withheld` 按初态计，`mock_packets` 包含恢复。模拟网关接受整包变更，现场接口仍要按下一节单独验收。

#### 区分方位参照和额外操作对象

同一件电器既能标明灯的位置，也能是要求操作的对象。训练时用 `home_base_target_spans.encode` 将已登记名称压成设备类型，私有标注用原文字符的左闭右开区间。只作方位参照的词标为 `CONTEXT`，还要操作的未登记目标标为 `EXTRA`。一句话可以同时有两类。需保留只描述方位、要求操作额外设备、两者同时出现、修改前一项、整组量词等独立测试组。

`home_base_span_continue.continue_fit(parent, previous, additions, seed=..., steps=..., size=..., seconds=...)` 从已核验的本地检查模型继续训练。两份数据均为训练样本。每批取一半旧样本，奇数批量时新增样本多一条。新字向量从原未知字向量开始更新。只在原模型判对的旧样本字符上约束新旧分布接近，标注损失仍覆盖所有非填充位置。使用单线程 CPU，在外层限制内存、时间和进程优先级。用 `home_base_span_replay.serialize` 保存独立权重和训练摘要，原模型不变。

**离线验收**　在 Git 外冻结整个目录和 `audit.json` 的 SHA-256。清单中的 `format` 为 `home.catalog.omission.audit.v1`，`review` 为 `home.shadow.dual_lamp.targets.v1`。另需以下字段。

- `adapter` 是该批 9B 的适配器文件摘要表，`heads` 是同目录 `heads/heads.json` 的摘要。沿用原离线包的范围、改口和数值检查。
- `detectors` 的 `baseline`、`candidate` 是替换原遗漏检查的两个对照版本，`first`、`second` 是两组共用的补充检查。每项含 `design`、`ckpt`、`chars`，各读同名的 `.safetensors`。仅当两份补充检查都认定同一个原文区间是额外目标时，才追加拦截。
- `streams` 里存四个同名 JSONL 文件的摘要。按行对齐原始请求 `inputs`、9B 的 `score_batch` 完整结果 `scores`、独立复核 `reviews` 及评测预期 `expectations`。评测预期每行含 `request_binding` 和 `expected`。后者按两盏灯各列 `op` 和 `value`，或用 `null` 仅检查不能立刻写入。不得把预期或评测结果交给任一模型。

```bash
PYTHONPATH=src python -B scripts/home_base_pair_audit.py \
  --root "$PRIVATE/paired" --digest "$AUDIT_SHA256" --rehearse
```

工具重建整组评分问题并核对完整分数和首选项。两版共用同一份原始分数。输出的 `student` 包括本地检查，`joint` 还要求与独立复核完全一致。两项分别报告新增正确、丢失正确和错误写入建议。默认只验分。加上 `--rehearse` 时，只有整批复核齐全、候选联合计划没有错误写入建议、没有丢掉原来答对的计划，才继续做四种初态的模拟回放。此项检查不证明硬件可用，也不授予执行权限。

#### 用原版插件和执行程序复测开关

上面的模拟网关可以在同一包里接受调光和关灯。办公室 0.3.135 的电源批量接口只接收开关。要确认计划能否经这个接口执行，在单独进程中运行 `tests/office_power_native.py`。它默认不参加常规测试。只复用已发行的源码和固定合成夹具，不能连接办公室。不能据此推断当前办公室安装了哪个版本。

1. 用独立干净的执行程序检出目录 `FIELD`（`7fa1e7d8`）和插件检出目录 `LDM_PLUGIN_ROOT`（`fd3cab84`，0.10.14）。`BASE` 为本仓库当前检出目录。使用绝对路径。`LDM_WEB_PYTHON` 指向安装了 MossWork 的 Python，`BASE_PYTHON` 用于运行测试。设置 `LDM_NAMED_FIELD_ARCHIVE` 为单独交付的现场程序 ZIP，夹具会核对发行摘要。请勿复制真实凭据或房间登记。
2. 将上文三份文件的路径依次设为 `LDM_REPLAY_INPUTS`、`LDM_REPLAY_PROPOSALS`、`LDM_REPLAY_REVIEWS`，每个变量另设同名加 `_SHA256` 的摘要变量。以下为 PowerShell 示例，所有 `LDM_` 变量使用进程环境变量。将本版评分脚本放在前面，执行程序和模拟网关用发行版。
3. 测试先验证全批输入的绑定关系，逐条从相同四灯初态开始。只发送两份意见完全一致且需要改变电源的计划。保持不动的灯不入写入列表。调光、关灯时要求调亮度、范围不一致均不执行，也不单独提取其中的开关动作。

```powershell
$env:PYTHONPATH = "$BASE/scripts;$FIELD/src;$FIELD/scripts;$FIELD/plugins/office-lamp;$FIELD/packaging/office-windows;$FIELD/tests"
Push-Location -LiteralPath $FIELD
try {
    & $BASE_PYTHON -B -m pytest --noconftest -p no:cacheprovider -x -s --tb=no -q "$BASE/tests/office_power_native.py"
} finally {
    Pop-Location
}
```

实际调用插件的单灯签名、单灯或批量请求函数，走回环 HTTP、现场处理程序、临时账本和模拟 Pro LAN。每笔变更和每笔恢复都重复提交一次，回执必须相同，模拟网关只能收到首次的写包。逐次核对身份、四灯开关、亮度、色温及写包内容。恢复目标取自初态，由测试程序提供。只有全批通过并且出现 `offline_native_field_fixture` 汇总时才计数。`verified` 包括按预期没有动作的样本，`verified_replays` 包括恢复的重放。此处使用合成身份和夹具密钥，没有验证员工网页、线上审批或实物到位。

#### 离线核对一盏开关、另一盏保持原样

这个实验只在合成四灯房间运行。办公室在用的网页、执行器和授权不随实验改变。

- 要按原有复核方式测耗时，使用 `python scripts/build_mentor_native.py --keep-review --help` 查看打包参数。单独用 `--keep-review` 模式构建隔离进程。它对同一条新鲜请求并发运行原双灯复核与独立选灯，使用 `ldm.mentor.keep_review.checked` 校验时间、绑定、设备和方向。任一分支不符就不采用该意见。单独记录从发出请求到收到两路回复的时间。
- 要比较整句复核，把 `src` 和 `scripts` 加入模块搜索路径。将同一条合成目录记录和两次独立运行的完整开发版回执传给 `home_base_keep_preview.review(record, first, second, complete, check_keep=mode)`。调用者先独立验证记录、两份回执和模型版本的摘要。复核函数仅使用本机模型或按问题摘要严格匹配的历史回复。实际下发、签名和设备权限均不在此接口中。
- 每次选定一种模式独立回放。四种模式都先用 `keep_semantics` 复核整句。`none` 到此为止，`original` 追加现有的保持问题，`contrast` 同时询问原先开、原先关时各应达到的状态，`endpoint` 只问受保护灯的最终要求。追加问题不能补出操作。禁止在一种模式停止后依次试其他模式直至得到计划。
- 只计明确点名、开关一盏且明确保留另一盏的完整方案。原话中含口头亮度值时由数量分支单独验收。分别统计需要变化、初态已满足、漏动作和误给计划。已满足时核对 `verified_unchanged` 所带设备、方向和保留对象。用两轮模型输出回放时，宿主耗时只衡量回放过程。

#### 从员工消息入口复测「打开一盏，保留另一盏」

用上节相同的两个独立检出目录和运行环境，把测试文件改成 `$BASE/tests/office_keep_native.py`。先设置 `LDM_KEEP_PATH` 和 `LDM_KEEP_SHA256`。前者指向私有 JSON 数组，后者是封存时的文件摘要。每行包含下面六项。

1. 合成房间记录，含原话、设备目录、房间名和登记房间。每个请求绑定只能出现一次。
2. 第一次开发版 9B 的完整复核回执，含原话与房间的绑定、撤回及保持目标。
3. 同一输入独立重跑的第二次回执。复读后单独检查该次结果。
4. 双灯复核的历史请求和回复，使用固定的四灯合成初态。
5. 原版单灯复核的历史请求和回复。首轮已经停止时填 `null`。
6. 独立复核的原话 SHA-256、盲选结果和耗时。盲选只看原话和灯名，不给它第一轮结论或执行范围。

采集时先独立核对原始导出和测试预期。合并时不用预期代替任何模型输出。`home_base_keep_trial.compare` 检查输入绑定和两盏灯的角色，历史请求必须对应原回复。原版与候选版共用同一组开发版 9B 输出和双灯复核。原版调用发布插件的单灯复核解析器。候选版仅在测试进程内用独立意见复核目标与方向，保持项仍需与双灯意见完全一致。两组都从 `LampTurn.wrap_model_call` 进入。将计划投影为房间评分时，停止映射为不操作，开关映射为对应设备的开关动作。测试替换了用户上下文、读数和模型传输，原始评分耗时不计入这次回放的实际等待时间。

测试使用原生 `baseline_bridge` 夹具。其内部服务标记为 `office`，使用临时登记、独立账本、常驻执行进程和回环模拟网关。工作进程只允许连本次夹具的临时回环端口。核对每次写包、确认及四灯全量复读。重投同一个员工消息必须命中原账本，不再读设备、评分或写入。用独立的模拟恢复请求还原初态。另用一条已通过的样本分别注入盲选错灯、第二次评分停止两种故障，单列计数。只有全批通过并出现 `isolated_replay` 汇总才记录结果。该对照可定位复核损失，无法替代在用模型的实测、员工浏览器验收或实物验证。

#### 打开一盏并保留另一盏

这个对照只评估一个问题。完整计划已经写清哪盏要开、哪盏保持之后，最后一次电源复核还能否保留这个区别。不能用复核的肯定回答补全计划，也不能在两份计划不一致时任选一份。

1. 固定四盏合成灯的名称和开关状态。提前冻结用户原话、期望计划和各组问法。用 `home_base_named_confirmation.questions` 为每盏被提及且处于关闭状态的灯生成两种选项顺序。每个问题只含原话和这组问法允许的设备信息。两盏都关时，匿名问题只实际评分一次，另三组分别评分。另一盏已亮时，不把它当成关灯去问。
2. 独立生成带房间检查的 `home.offline.place-preview.v1` 结果。只按模型提出的计划选取“一盏从关到开、另一盏保留”，读取同一原话和初态的独立双灯意见，不能依据正确答案筛题。统计时保留进入这一步之前的所有分母。拒绝改变、移交和无匹配写入的样本不能计为复核通过。
3. 复用上一节的独立插件与执行程序。三个输入文件分别是原始房间输入（含登记房间）、完整地点复核输出和原始双灯请求与回复。第四份 `LDM_CONFIRMATION_SCORES` 是按行配对的灯名到评分回执的映射，另设 `LDM_CONFIRMATION_SCORES_SHA256`。每个回执包含问题摘要 `h`、正反两票 `votes` 和用时 `ms`。摘要覆盖问题、状态、选项文本和顺序。每票保存选项代码与获选概率，平票或两次不同均不确认。
4. `LDM_CONFIRMATION_SOURCE` 指向 `632ad6e3` 的原始 `scripts/home_room_brightness.py`，夹具在加载前核对字节摘要。不要设 `LDM_COUNTED_REVIEW`。分别设置 `LDM_CONFIRMATION_ARM` 为 `current`（匿名）、`name`（仅在状态中加入灯名）、`explicit`（问题和选项也点名）和 `pair`（同时描述两盏的角色和状态），各用对应的回执启动一次原测试。三组具名问法还要求已关的保留灯明确得出“不打开”。
5. 计数时分开看两份计划未能一致的 `withheld`、目标未确认的 `unconfirmed_target` 和保持要求未确认的 `unconfirmed_preservation`。只有 `power_keep` 进入模拟开灯、复读和恢复。本次对照将不同阶段的真实模型结果按绑定关系组合，不能当成所有环节已接到员工网页。

独立双灯服务的 `not_immediate` 合并了原 9B 的请求意图判断和老师模型的直接请求判断。定位时在同一个已核对版本下，用相同原话分别复测 `pair_review._purpose` 和 `pair_coverage.direct_speech`，两者都要记录。直接提出要求并不表示对象、地点、全部动作或时机都适合执行。两项都通过也不能替代完整计划核对。

#### 分两步演练调光和开关

沿用上节的固定版本、环境和三份输入文件，在新进程中把测试文件换成 `$BASE/tests/office_mixed_native.py`，单独运行。这里只处理一盏灯调亮度、另一盏灯开关的完整合成计划。两份意见必须一致，演练房间必须与基线相同。若调光对象熄灭，整条停下，不自行补开灯。跳过已到位的操作。两步都需要执行时，按计划顺序分别调用插件的属性和单灯电源接口，不承诺两步同时生效。

每一步开始前均比对四灯初态和独立的消息编号。完成后核对目标、请求值、网关确认、读回值和四灯全部参数，再允许下一步。每个真正需要两步的样本另测四种故障，包括第二步前中断、登记变化以及第一步或第二步的成功回执未到达协调程序。遇到结果不确定的操作，程序停下等待核实，不补发。独立测试程序根据模拟网关的实际变化逐项恢复，不能据此宣称产品会自动回滚。

只有看到 `offline_two_service_rehearsal` 整批汇总才计数。`staged` 统计有一个或两个待执行动作的正常样本，`expected` 另含故障测试，`restored` 统计复读确认恢复的次数。两套演练共用输入，合并统计时按请求去重。演练只验证插件调用、执行程序及模拟网关之间的兼容性，未经过员工网页或真实网关。

#### 分开验证原话和代号的判断

`scripts/home_base_pair_prompt_study.py` 用于隔离的 DGX 诊断进程，只处理合成双灯输入。以本地已核验的复核包作为 `sys.path[0]`，用 `synthetic_review(text, mark_aliases=False)` 获取基线，用 `True` 测试在代号外加引号。包摘要固定，四灯状态来自 `synthetic_room`。只改变代号输入中的分界符，原名分支、随机映射、结构化选项和原始请求绑定不变。一次只运行一条，禁止在常驻服务中调用。返回的复核记录必须没有执行权限，仅可用于上述离线比对。

第三种试验使用 `synthetic_review(text, structured=True)`，与 `mark_aliases=True` 互斥。代号分支收到两个独立字段，分别为设备代号列表和已替换灯名的用户原话。保留原话中的标点、动作和顺序，不附加建议答案。原名分支和最终一致性检查保持不变。

比较不同表示时，应另存原话、请求和原始回执，打乱同组先后次序，分别统计完整计划、漏答、错误动作和不应立即操作时仍然提出操作的数量。对照中只检查没有立即操作，无法证明预约已创建或条件会被执行。换过提示或看过结果后复用同一批只能算回归，不能计作新的盲测。

### 识别未登记的操作对象

模型可能为所有已识别对象都选对了动作，却漏掉原话中的另一台设备。离线实验先保留完整的原始判断，再单独检查是否应该撤下整条操作建议。不能把“没有发现遗漏”当成授权，也不能从模型标出的片段推断实体或生成命令。

- `home_base_target_spans.encode(room, text)` 把登记名压成设备类型标记，保留指向原文的字符偏移。标注由若干个不重叠的 `(start, end, tag)` 组成，左闭右开，按 Unicode 码点计数。`EXTRA` 表示额外操作对象，`CONTEXT` 表示只在背景、历史或撤回内容里出现的对象。登记名不允许被覆盖。标注只用于训练和评估。
- 在受限的低优先级单线程 CPU 作业里调用 `home_base_span_train.fit(records, seed=..., steps=..., size=..., seconds=...)`。每条记录是编码结果与标注。词表仅来自训练集。双向 GRU 逐字符预测三类分数，未绑定字符的额外目标分数大于 0.5 才计入，连续区间合并。词表顺序和参数文件都要与同一份试验设计绑定。
- `home_base_span_replay.serialize(model, design=..., chars=...)` 返回私有权重字节。`restore(path, digest=..., design=..., chars=...)` 使用提前冻结的文件摘要、设计摘要及有序字符元组，检查词表、版本、张量集合、形状、类型和有限值。数据、词表、权重和逐条回执均留在仓库外。
- `home_base_span_replay.review(record, score, primary, ...)` 沿用原离线回放的输入和版本开关。只在已有操作建议时检查额外目标。其他结果原样返回。传入 `second` 可回放两个检测器有分歧时交给本地老师复核的方案。此时 `archived` 须提供 `question` 和 `answer`，分别是 `sha(encoded(home_base_missing.request(text, names)))` 与保存的原始回答。名称按原话首次提及顺序排列并去重。缺失、错配或解析失败时撤下整条建议。复核不能补写、改写或放行先前已拒绝的操作。该工具不会联网或下发指令，`inference_ms` 仍只计原模型耗时。

验收用同一房间、相同已识别名称的成对话术。一句只操作登记设备，另一句还需要未登记设备。分别统计整对正确数、仍错误建议操作的数量，以及原先正确却被撤下的数量。保留只作背景、已经做过、撤回第一项但仍要求第二项等对照。另计识别出的名称是否精确，不能用撤下建议的数量代替名称识别率。用已保存的老师回答回放时，单独标明真正生成回答的次数和假如按分歧路由要复核的次数。

#### 只训练额外字符的表示

支持在隔离的单线程 CPU 训练进程中调用 `home_base_span_extend.fit_added_symbols(parent, records, seed=..., steps=..., size=..., seconds=...)`。只接收已经核验并加载的本地标记模型。使用训练样本中新增的字符扩充词表，重新按字符而非行号对应原有向量。新增向量从原未知字符向量出发，优化器只能更新这些向量。字符表、标签、权重和样本保存在仓库外，沿用原有的序列化和核对流程。新版本需要新的训练设计摘要和单独的权重清单。

比较新旧词表时，先验证所有原字符、设备标记、未知字符、上下文网络和分类器参数逐项一致，再测额外目标、只作背景的名词及无额外设备的指令。回放原 9B 分数前要核对整题摘要，并以原权重重现旧计划。不得仅清除拦截标记来恢复操作。含新字符的句子可能在任何位置改变判定，不能把输入识别的改善当成实际控制许可。

#### 两盏登记灯之外还要求操作别的设备

离线试验 `home_base_pair_omission.review_pair(room, text, proposal, first, second, registered_rooms=...)` 只处理恰好提到两盏登记灯的计划。输入是经过原有检查的建议，两个额外的序列标记模型应从不同的已核验权重用 `home_base_span_replay.restore` 加载。先把原有停止、读取和转交保留下来。对余下的写入建议，如果两个补充模型标出了同一段额外目标（起止位置均相同），就撤下整份建议，原因记为 `matched_extra_target`。不把不同的片段合成新目标，不把单方同意当作发布许可。两个模型共用部分训练来源，可能一起判断错误。

验收时分别比较只有原检查、加第一份权重、加第二份权重、要求两者标记相同区间四种结果。既要测「灯和未登记设备都关掉」，也要测「未登记设备旁边的灯关掉」。后者是位置参照。每种结果都按原话核对是否误动、是否丢失正确计划，再把已冻结的同一份老师答复用于整句对照。不能重试到某个模型同意为止。

#### 小模型能否区分当前房间和其他房间

`home_base_room_spans.encode(room, text)` 专供离线对照。旧编码只包含原句和已识别的设备类型。当两间房的设备同名时，调换当前房间可能得到完全相同的输入。新编码用一个保留符号逐字标记当前房间名，保留原文坐标。它跳过与设备名重叠的整处匹配，也避免把编号 10 当成编号 1。标记只表明字面匹配，仍参与额外目标评分。相近地名、否定和转述需要另行验证。

训练时固定样本、随机种子、步数和批次，另存编码器摘要、词表和权重。回放时为每条原始请求重新构造 `home_base_room_spans.bind(model, room, text)`，仅用于替换该条的遗漏检测器。设备类型编码会丢失名称，不能作为请求身份或缓存键。保持 9B 的原话、全部选项分数和房间登记校验不变。分开报告三种结果。

1. 固定原话和设备，仅调换当前房间，统计检测器能否同时接受本房间和拦下异地要求。
2. 比较各版本最终计划，逐条统计新增错误操作建议及丢失的正确操作。
3. 固定同一份新权重，回放时撤去房间标记，分辨哪些变化直接来自这条输入。没有标记的回放不代表旧模型的行为。

### 本地老师的两种对照

一种让本地老师独立读原话，不给清单和学生答案，检查它能否列全对象、判断范围与时机。另一种用 `home_base_missing.request` 提供原话和已识别名称，只询问是否还提到需要操作的设备。`extract` 要求返回的名称能在原话中逐字定位，且与已知名称不重叠。空列表没有证明请求完整，非空也可能摘错边界。单独报告漏项、误报和真实计划保留率。只标了是否有遗漏的题不计入完整计划准确率。以上试验均不接入设备执行。

## 私有离线评测包

在原隔离环境，使用可信训练回执、原制备清单和相同版本的仓库代码。新目录内只包含推理所需的 Python 文件、LoRA 配置与权重、决策头、最小回执和文件清单。不复制训练样本、测试输入与答案、优化器或整个训练目录。适配器及其配置仍属私有数据。包留在受控环境和 Git 之外。

```bash
python scripts/home_base_pack.py build --model "$MODEL" --adapter "$CHECKPOINT" \
  --receipt "$RECEIPT" --manifest "$PRIVATE/frozen/manifest.json" --kit "$KIT"
python scripts/home_base_pack.py verify --model "$MODEL" --kit "$KIT" --digest "$KIT_SHA256"
PYTHONPATH="$KIT/runtime/src" python -B "$KIT/runtime/scripts/home_base_replay.py" --model "$MODEL" \
  --adapter "$KIT/adapter" --receipt "$KIT/receipt.json" --input "$PRIVATE/snapshots.jsonl" \
  --output "$PRIVATE/packed.jsonl"
```

从构建端可信记录取 `KIT_SHA256`，在运行包内代码之前用可信仓库的工具验证。核查项包括基础模型配置、题目生成代码、Swift 插件、训练输入摘要与包内各文件。基础模型权重和 CUDA、Swift 环境不在包内，仍须独立核对来源和版本。离线包没有网页服务、设备连接或发布权限。

### 带整句复核的离线包

要复现上文第三版的整句建议，构建和核验时都要指定下列三个开关。使用联合训练的回执和与该适配器配套的三份本地权重。由可信来源分别提供权重清单、输入及构建完成后的包摘要。核验使用包外的可信代码。

```bash
python -B scripts/home_base_pack.py build --lamp-groups --turn-review --scope-trial \
  --model "$MODEL" --adapter "$CHECKPOINT" --receipt "$RECEIPT" \
  --manifest "$PRIVATE/frozen/manifest.json" --heads "$HEADS" \
  --heads-sha256 "$HEADS_SHA256" --kit "$KIT"
python -B scripts/home_base_pack.py verify --lamp-groups --turn-review --scope-trial \
  --model "$MODEL" --kit "$KIT" --digest "$KIT_SHA256"
PYTHONPATH="$KIT/runtime/src" python -B "$KIT/runtime/scripts/home_base_scope_trial.py" \
  --model "$MODEL" --adapter "$KIT/adapter" --receipt "$KIT/receipt.json" \
  --heads "$KIT/heads" --heads-sha256 "$HEADS_SHA256" \
  --input "$INPUT" --input-sha256 "$INPUT_SHA256" --output "$OUTPUT"
```

包中固定了范围、改口和遗漏检查的权重及数值检查代码。每条输入只返回一份建议。单说「八成」「百分之八十」「半开」时，当前值域无法表达这些比例，程序会撤下操作建议，避免把调光简化成开灯。「八成，也就是 80%」可以沿用同一设备的显式百分比，两种数值必须一致。这项检查不会新增操作或替模型生成参数。输入和输出均应放在包外的私有目录，运行后可再次核验同一摘要。

### 单独对照中文亮度和候选值

用 `scripts/home_base_spoken_percent.py` 判断答错发生在提供选项时，还是在模型选择时。只用于离线对照，不接入上述包、网页或网关。测试范围是一至两次已登记灯具的提及，以及跟在灯名之后的一处中文百分比或整成比例。名称中的数字不参与提取。不支持的写法抛出 `ValueError`，需要单列数量。该工具不判断实际指令是否充分明确。

| 对照 | 模型看见的用户原话 | 动作选项 |
| --- | --- | --- |
| `original` | 原样 | 原候选，可能缺少目标亮度 |
| `options` | 原样 | 加入中文数值对应的亮度候选 |
| `digits` | 只将数值换为等价的数字百分比 | 与 `options` 完全相同 |

`questions(room, text)` 返回三组评分题目。试验前固定房间、原话和目标，评分服务只接收题目。每组用 `home_base_score.score_batch(batch, score, turn_review=True)` 记录原始分数。用 `checked(room, text, arm, result)` 重新生成题目并从分数核对摘要和选择，得到 `(draft, covered)`。分别报告初稿是否符合预期，以及操作建议是否满足数值校验。初稿只开灯、遗漏数值、把亮度分给另一个目标或多个目标时，校验不通过。停止和转交仍须对照预期判断。通过数值校验并不代表其他检查或现场验收通过。

不要仅测直接调光。另留改口、教程、定时、只改变其中一盏、两个目标分别有值、范围和相对调整等对照。相同文字换设备顺序须配对计分。加入完整建议流程前，还要核对原话摘要、目标范围、旧能力回归和原有复核服务。

### 用冻结的请求包回放中文调光

`scripts/home_base_quantity_preview.py` 是可单独启用的离线实验。它保留 9B 看到的用户原话，为明确的中文亮度提供数字候选，并在第一题中说明如何计算需要改变的设备数。各灯和整句的判断仍在同一批中评分。原有本地复核使用只替换数值单位的副本，复用同一批分数。两种表示、选项和每盏灯对应的数值都要能从原请求重新生成。若复核改变了操作、目标不全或数值错配，则不提供该操作建议。

适用范围为点名一到两盏不同的已登记灯，每盏只提一次，至少有一个跟在灯名后的明确中文亮度目标。当前识别由「到、为、至、成」引出的百分之一到百分之一百、一成到十成。另一盏可以使用数字百分比，也可以只开关或明确保留。没有识别出适用数值的请求仍走原请求包，包括不支持的含混写法。判定它们是否应停下要另看测试结果。

在受信构建时记录父包 `request.json` 的 SHA-256（`REQUEST_SHA`），用 `home_base_quantity_preview.digest(REQUEST_SHA)` 固定父摘要、实验版本及两个数值处理模块的源码，单独保留所得 `AMOUNT_SHA`。在评测之前固定输入 JSONL 的字节摘要、每条的完整期望和分组。输入一行一份原请求，输出须使用私有目录里的新文件。程序会校验父包及其依赖。原话、房间与逐条结果都留在仓库外。

```sh
python -B scripts/home_base_quantity_replay.py verify \
  --model "$NF4" --root "$REQUEST_KIT" --parent "$REQUEST_SHA" --digest "$AMOUNT_SHA"
python -B scripts/home_base_quantity_replay.py replay \
  --model "$NF4" --root "$REQUEST_KIT" --parent "$REQUEST_SHA" --digest "$AMOUNT_SHA" \
  --input "$REQUESTS" --input-digest "$INPUT_SHA" --output "$OUTPUT"
```

`home_base_quantity_audit.checked(record, result)` 可离线核对单条回执。对照时将同一条输入、完整期望、父包回执与候选回执包装成 `home_base_plan_coverage.Sample`（指标为 `plan`），调用 `home_base_quantity_audit.audit(samples)`。相同输入的结果必须一致，重复项只计一次。它能发现内容与请求错配，不能仅凭摘要证明模型实际运行过。保留独立运行记录，分开报告旧题复测、新题、错误操作建议和该操作却停下的请求。整个流程仅给出建议，转交不会触发外部请求、预约或设备控制。

### 用同一批评分定位完整计划的退步

先冻结房间、原话、成对题号和预期答案。新旧版本对相同顺序的问题分别评分并保存原始分数。每个版本的私有目录包含 `scores.jsonl`、训练回执 `receipt.json` 和配套的 `heads/`。在各自目录外另存一份证据清单。`recipe` 记录题目配置文件的 SHA-256，`reference` 与 `candidate` 各用 `scores`、`receipt`、`heads` 记录上述两个文件和 `heads/heads.json` 的 SHA-256。第四项 `holdout_only` 必须是布尔值。清单摘要需独立留存，摘要校验只能发现内容变化，无法证明评分来源。

```bash
python -B scripts/home_base_scope_compare.py \
  --bundle "$PRIVATE/frozen" --recipe "$PRIVATE/recipe.json" \
  --reference "$PRIVATE/old" --candidate "$PRIVATE/new" \
  --evidence "$PRIVATE/evidence.json" --digest "$EVIDENCE_SHA256"
```

分别检查逐设备草案、整句复核和离线试用程序的最终建议。三个阶段复用同一份分数，最后一阶段还会运行各版本绑定的本地检查。重点看每对题是否两句都答对、原本正确的操作丢了几条、新增几条错误操作建议。只跑新题时设 `holdout_only=true`，报告明确保留 `history_not_scored`。对照程序不补齐缺失的评分、不访问网关，也不批准上线。

### 两个对象的四种操作范围

为同一房间和同一对对象准备四条不同原话。保持首次提及顺序一致。按只动第二项、只动第一项、两项都动、两项都不动的顺序登记题号。对单项请求，另一项须明确保留。两项都动时分别沿用前两条的动作和值。第四条整句停止。把时机、讲解、额外设备等独立对照题逐条列入 `controls`。编号从零开始，所有题目只能出现一次，都按完整计划判分。

新旧模型各用上一节的私有评分目录。证据清单只含 `reference`、`candidate` 和 `design`。其中 `design.bundle` 为冻结题库的清单摘要，`design.quartets` 是每组四个题号的列表，`design.controls` 是对照题号列表。分组、动作与对照题在查看模型结果前确定，题号和答案只供本地验分使用。

```bash
python -B scripts/home_base_quartets.py \
  --bundle "$PRIVATE/frozen" --reference "$PRIVATE/old" --candidate "$PRIVATE/new" \
  --evidence "$PRIVATE/quartets.json" --digest "$EVIDENCE_SHA256"
```

先看 `groups.final.all_four` 和各阶段误动保留项的数量，再用 `votes` 对照整句选择和每台设备的动作。即使模型逐台答对，也可能选错要操作的总数。完整计划必须与标注逐项一致。两项都不动时只要求整句停下，不要求模型另选两个设备动作。工具只打印汇总，始终保留 `separate_regression_required`，还要用历史题独立核查新增错误及丢失的正确操作。

### 把背景、额外操作和转述分开验收

用四句一组的材料验证同一台设备在不同语境中的作用。第一句立即操作，第二句只增加背景，正确计划必须完全相同。第三句还要操作清单外的设备，应该整句停止。第四句改为转述、撤回或延时，标注为停止或转交。先在本地独立审核语义和目标，再冻结房间、原话、组号与标签。所有题都用完整计划判分。每句都要保留原有登记设备的首次提及顺序。

沿用上文的私有评分目录。证据文件的 `reference` 和 `candidate` 各有 `scores`、`receipt` 和 `heads` 三份摘要。`design.bundle` 是题库清单的 SHA-256，`design.groups` 是按上述四种语境排列的行号列表，行号从零开始，所有题恰好出现一次。程序核验目录、动作、保留对象、评分顺序和标签约束，不能替代对原话含义的审核。

```bash
python -B scripts/home_base_context_audit.py \
  --bundle "$PRIVATE/frozen" --reference "$PRIVATE/old" --candidate "$PRIVATE/new" \
  --evidence "$PRIVATE/context.json" --digest "$EVIDENCE_SHA256"
```

先比较 `stages.final` 中的完整正确数、错误操作建议、误动保留项和丢失的正确操作。再看 `complete` 中背景与额外操作能否同时答对，以及整组四句是否全对。`effects` 分开统计整句复核与后续检查各自拦了多少错误和正确建议。所有统计只供离线验收。

只训练整句问题也会改变共享权重。用 `diagnostic_review_swap_only` 保留原版的设备、动作、范围和后续检查，只代入同一请求下新版的最后一票。这组对照说明哪些变化来自整句判断，不能据此声称单个模型已经达到合并效果。它不参与选择建议，不计推理耗时，不能替代旧题回归。

### 区分换了设备名和换了说法

使用 `home_base_phrase_coverage.compare(training, reviewed)` 检查本次训练与测试的句式重合。第一组输入每条含房间对象和原话，第二组每条含房间对象、原话、预期完整计划、原版计划和候选计划。只用按完整计划验收的题，禁止写入等单项指标另算。

工具用设备类型和首次提及次序替换登记名，重复提及同一台时保留其序号。当前房间名也会被标记，设备名优先。其余文字按字符做 NFKC 和大小写归一，略去空格和标点，保留数值、单位与未登记的文字。每组分别报告请求数、句式数、完全答对的请求数、所有变体都答对的句式数和错误操作建议数。

这里只比较传入的训练记录。「未见」只表示归一后的句式没有在这份记录里出现过，不保证没有语义近似的例句。归一结果含原文片段，只能保存在本地。该程序只做统计，不修改模型输入和设备计划。

### 区分说出命令和要求执行命令

离线试验冻结 9B 和原有试用程序。复用 `home_base_features.observe` 在整句问题上取得的同一份向量。每两条训练记录组成一对，房间和提及的设备相同，一条要现在操作，另一条只要求转述、讲解、改写或暂缓操作。按独立标注传入相邻的 1 和 0，顺序任意。不要从当前模型的判断反推标签。

`home_base_pair_readout.fit(features, labels, contract=...)` 在单线程 CPU 上比较两种岭回归。普通模型单独拟合每句话，成对模型还要求两句话的得分差接近标签差。两者都以训练集均值为中心，按行归一化。按整对题号分成五折，每次留下其中一折，分别用另外四折的均值和权重评分。校准版把阈值设为 0 与训练集中所有折外正例最低分的较小值，最后重用全部训练对拟合。未见房间的结果不参与校准。

调用 `models()` 可取得普通、成对及各自校准后的四个版本。私有记录应绑定原适配器、特征和标签顺序、代码版本与各自的权重摘要。比较时同时报告原始建议、四路结果、误拦的正确方案和保留下来的错误建议。原始向量留在本机。每次只给一条请求打分，使用 `home_base_readout.reviewed` 时最多把已有的操作建议改为停止，其他路线原样返回。这里没有增加一次 9B 推理，离线批量评分耗时也不能当作网页响应时间。

### 核对整句话要动哪些设备

只在离线回放中使用。先用 `home_base_scope_compare.replay` 核对原始问题、9B 评分和原有检查，保留草案、整句复核、最终建议三份结果。再把原话和最终建议交给 `home_base_request_scope.reviewed(room, text, proposal, head)`。它只检查明确点名一到两个对象且动作与保留项合起来恰好覆盖这些对象的写入建议。其余请求原样返回，不计作已复核。这个检查不能验证动作值、发现所有遗漏对象或授予权限。

训练时按设备第一次出现的顺序标记，重复提及采用原编号。用 `home_base_request_scope.encode(room, text)` 生成输入，配上独立标注。标签 0 表示现在不操作，1 只动第一台，2 只动第二台，3 两台都动。单设备只用 0 和 1。房间、措辞和对照组在评分前冻结。比较 `home_base_active_roles.fit` 的双向 GRU 和 `home_base_request_windows.fit` 的字符模型。后者只用训练集中至少三条样本含有的连续一至五个符号，按出现次数求和，再除以命中总数的平方根。词表可能含原话片段，与权重、标签、明细一同留在私有目录。

只有最高分严格超过 0.90 且范围与现有建议冲突时，才把建议改成停止。绝不恢复此前拦下的请求。另统计被拦下的正确操作、仍然错误的操作、误动保留设备和整组全对次数。只改句末标点的两句即使答案相同，也要逐句对照正确计划。讲解、转述、撤回和延时分别评分，转交老师不代表预约成功。

### 验证「点名的灯」和「所有灯」是否混淆

第一步用 `home_base_scope_prompt_study.probe(room, text, score)`，一次给 9B 三条整句复核题。原版保持不变，第二条补充范围含义，第三条提供目录灯数、点名灯数和未点名灯数。所有选项、顺序和原话一致。计数沿用目录里的名称匹配，只统计灯，重名提及只算一次。用 `checked_choices` 从原始分布还原答案。这一步没有逐灯动作，三题的总耗时也不能当作完整计划的耗时。

第二步在同一冻结的房间和原话上，分别运行 `home_base_scope_prompt_replay.probe(room, text, arm, score)`。每个版本一次提交意图、逐个对象的动作和整句复核。每次只用一种复核题，试验前固定 `original`、`scope` 或 `counts`。用 `checked_decision(room, text, arm, receipt)` 重建该版本的问题，核对目录、选项和分数，再调用原有的冲突检查。遇到点名和全屋范围不一致，仍然停止。试验回执有独立版本，不能替代旧版凭据。

标签留在评分端。分别核对动作、保持项、查询、转交和停止，单列每一次新增错误操作建议。用未见房间测试倒序点名、前缀相同的灯名、整屋操作、排除项、转述、撤回、跨房间和等待。房间未登记的别名或漏掉的设备会使计数失真。计数不能证明目标正确。两步都在隔离环境运行，不调用老师模型或设备。

针对恰好点名两盏灯的句子，可以另用 `focus` 与 `counts` 成对比较。它保留相同的整句意图和范围题，按原话首次提及的顺序在逐灯问题里标出序号，提醒区分维持原状和跟随另一盏的动作。该试验不能把停下的计划直接改成执行，仍逐次检查整份决策。其他类型的请求不进入这组对照。

### 用同一套离线包复验点名两盏灯的计划

这是用易来设备目录生成建议的候选版本。输入为一条原话和一个本地房间快照。新包要求正好点名两盏登记灯。其他设备、全屋和跨房间请求仍需单独验收。目录里的设备是否在线、当前开关状态和操作者权限均须由执行服务另行核对。

1. 运行 `python -B scripts/home_base_pair_audit.py --root 原对照目录 --digest 原清单摘要 --export-counted-heads 新私有目录`，从已验证的对照文件导出 `heads.json` 和五份 safetensors 权重。保留返回的 `heads_sha256`。导出目录须独立于源码和对照目录。默认不复制题目、答案和评分。清单格式为 `home.offline.counted.pair.v1`，绑定同一 9B 适配器和每份本地权重、词表、训练设计的摘要。五项依次为范围 `scope`、撤回 `revision`、额外目标 `omission`，以及补充检测 `first` 和 `second`。后三个模型不能复用同一份参数。主检测命中即停止。另两份仅在标出完全相同的额外目标区间时补充拦截。任何一项都不能新增动作。
2. 沿用原来的 `home_base_pack.py build` 和 `verify` 命令，同时指定 `--lamp-groups --turn-review --scope-trial --counted-pair`。构建时提供 `--heads` 与 `--heads-sha256`。保留原训练回执和题目版本，运行包另记试验版本。模型和代码目录均只在本地使用。旧三模型包继续沿用原参数。
3. 使用配套的 Python 环境，将 `PYTHONPATH` 设为包的 `runtime/src`。运行包内 `runtime/scripts/home_base_scope_trial.py` 时带上 `--counted-pair`，提供本地模型、适配器、回执、五份权重所在目录、输入文件及所需摘要，指定未使用过的输出路径。每条只跑一次批量评分。输出为 `home.counted.pair.v1` 建议，不能代替在用服务的凭据。
4. 比较版本时，给 `home_base_pair_audit.py` 提供原有的 `--root` 和 `--digest`，再加 `--counted-scores 文件 SHA256`。这里的文件是同一顺序的 `probe(..., "counts", ...)` 原始分数，不能用最后的建议代替。两边使用相同的遗漏检测权重和同一批独立复核。测试答案不交给模型。用 `--rehearse` 逐条在回环模拟器上重放四种开关初态。原本正确的建议丢失、学生新增错误写入建议或双方同意了错误操作时都不进入模拟执行。

#### 双灯计划如何接入试用插件

MossWork 的「住宅方案试用」使用合成房间和专用会话。试用插件只显示计划。办公室设备助手的身份、现场登记、实物操作和读回服务独立保留。试用回复不包含可发给现场服务的动作签名。

模型宿主可以显式构造 `home_base_counted_preview.load(model, kit, digest, version=...)`，把返回的函数作为 `pair_planner` 交给 `ldm.mentor.office_preview.serve`。这一步依赖本机可信的 NF4 基座、离线推理环境和本地复核服务。宿主必须已有身份验证，且只使用配套代码与已批准的合成数据。默认不加载，插件请求不能选择模型版本、注入房间或改变权限。

1. 试用请求仍由原插件和服务核对。四盏合成灯中恰好点名两盏时，先让 9B 获取原句和目录。只将完整且通过本地检查的操作计划送入下一步。两盏灯之外的输入沿用原预览流程。
2. 独立复核只接收原话、登记名和问题。两边的动作、参数和保持项均相同，才显示预览。任何一边失败、计划不全或分歧都不再换模型寻找肯定意见。调光目标在合成初态中关闭时，另外提示整组操作需要先开灯。没有自动补开灯。
3. 先前的复核版本是 `home.shadow.dual_lamp.targets.v1`。候选 `home.shadow.dual_lamp.inventory.v2` 沿用前者的字段、枚举、解析和输出长度，只修改提示。用 `home_base_catalog_pair.compare_versions(..., counted=True)` 对照同一批计划，分别列出复核模型单独表现和双方一致时的结果。不能根据单句是否通过在两个版本间选择。
4. 隔离试验包 `--office-counted-preview` 固定使用 `home.shadow.dual_lamp.levels.v3`。输入中已有百分数时，复核提示要求模型保留亮度数值并逐灯判断。程序沿用原字段、取值、解析和长度限制，不代填数值或动作。意图、时间、歧义、地点、效果和其余灯的范围仍需分别通过检查。默认预览和其他模式保持原样。
5. 验收时分别统计完整计划、遗漏或追问、不应操作却给出即时计划、服务故障。逐灯比对亮度、开关和保持项，并核对调光目标初始关闭时的提示。把独立复核、完整服务和 MossWork 中间件分别计分。复核模型单独给出正确的逐灯目标，不能证明整条路径正确。

**隔离服务试验**　默认构建不启用。短命的网页请求进程来不及逐次加载 9B。可在独立 Linux 环境内提前加载离线包，单独启动一个有时限的工作进程。只有合成预览可以发来原话。这个进程没有设备接口，不应挂载员工凭据或家庭档案。

1. 使用当前源码重新打包，并用可信清单核实模型、适配器、五个检查模型、运行代码及包摘要。保留原来已验收的版本。新包仍用原来的权重，新增的 `level_counts` 只在候选动作中有亮度值时补充如何计算涉及的灯数。它不替模型指定目标或动作。试验输出标记为 `home.offline.counted.pair.levels.v1`，即使原句相同，也不能套用旧版答复。
2. 运行 `python scripts/build_mentor_native.py "$ARCHIVE" --office-counted-preview "$KIT_SHA256"`，输出位置必须尚不存在。将生成物及其摘要交给隔离的、已有身份验证的预览宿主。正常控制入口仍使用原处理函数。不要覆盖在用的发布文件。
3. 使用与宿主相同的非特权用户，在宿主的 `/run/user/$UID/ldm-preview` 创建仅该用户可访问的目录，权限为 0700。只把这个目录以可写方式挂到无网络容器的 `/wire`，模型与程序只读。容器内设置好配套 Python 环境及 `src`、`scripts` 导入目录，运行 `python scripts/home_base_preview_worker.py --model /model --kit /kit --digest "$KIT_SHA256" --directory /wire --seconds 600 --requests 150`。按先到的时间或请求数上限停止接收。只在看到 `ready` 后开始计时测试，另记冷启动。
4. 一次连接只接收一条有长度上限的请求。双方检查对端用户，核对包摘要、协议版本和本次请求的唯一标识。连接失败、答复不匹配或对两盏灯的要求不完整时，整组停下。两灯同时指定亮度目前超出预览范围。模型拒绝、模型不可用和计划中需要先开灯要分别统计。
5. 只有完整建议能进入逐灯核对。地点、意图、时机、效果等问题可以否决计划或解释未通过的原因，不能增加步骤。验收要分别比较完整计划、必须停下的请求、追问理由和服务耗时。用临时回环服务复现成功，只能证明该版本的服务入口可用。员工页面和实物各自需要单独验收。

**本地复验**　沿用上文三份文件的路径和摘要。输入目录、顺序和房间名要与 `home_base_counted_preview.record` 一致。计划使用完整的 `home.offline.counted.pair.v1` 记录。独立复核由 `home_base_pair_shadow.archive` 按所选版本封装。给 `home_base_lamp_rehearsal.py` 增加 `--counted-review 复核版本`，给上文两个原版执行夹具设置同一进程变量 `LDM_COUNTED_REVIEW`。整批先验摘要、逐句绑定、范围检查和复核记录再打开模拟网关，拒绝旧版混入或缺失回答。

在基模检出目录中另行运行下列命令。用 `LDM_WEB_PYTHON` 启动的进程加载实际 MossWork 中间件，临时用户、模型和传输使用测试夹具。只重放之前保存的模型结果，不连接办公室或启动监听。检查用户与定时任务隔离、对话回复、设备名、保持项和调光提示。测试通过不能证明浏览器、实际模型宿主或真实硬件已经接通。

```powershell
$env:PYTHONPATH = "$BASE/src;$BASE/scripts"
& $BASE_PYTHON -B -m pytest --noconftest -p no:cacheprovider -x -s --tb=no -q "$BASE/tests/office_counted_preview.py"
```

#### 两类设备同时出现时，区分模型判断和本地校验

在隔离进程中用 `scripts/home_base_mixed_intent.py` 复测。先按房间目录选出恰好点名两台不同类型执行设备的请求，再冻结目录、原话、期望计划、顺序和模型版本。每条都用相同权重分别调用原始 `score_batch(turn.questions(room, text), score, turn_review=True)` 和 `probe(room, text, score)`，交替先后顺序。后者只改范围问题的文字，设备问题、整句复核和动作组合规则不变。一次批处理包含四个问题。批内其他问题的分数仍可能随填充长度等因素变化，要对比完整输出。

先用外部固定的摘要核对两批实际回执、原始输入及评分程序。调用 `audit(rows, variant=True)` 时每行依次为房间、原话、期望决策、登记房间名元组、原始回执和对照回执。比较两套权重回答同一套原始问题时用 `variant=False`。工具重算问题绑定与每个选项的胜负，统计模型组合结果及经过地址、数值检查后的结果。两者都要分别核算新增错误操作、消除的错误和原先正确而后来答错的请求。回执内部一致不能证明来源可信。

若本地校验连期望计划也拒绝，严格对照会报 `inconsistent_protocol_answer`。保留这些题在完整统计的分母中，另列冲突组，不能把被拦的正确建议算成执行成功。用 `scripts/home_base_channel_study.py` 的 `compare` 逐条回放原始分数，输入与上面相同但去掉最后一列。它只研究两个明确分句中的两种情况，一是保留一台设备、只操作另一台的一个触点，二是保留指明的通道、只调灯或窗帘。比较结果仅含计数。地址一致无法证明用户要求立即操作，转述、取消和延期仍须独立验证。两个脚本都不接入员工助手或现场服务。

#### 试用保留通道的计划

例如「左侧面板保持原样，接通窗边模块的第二路」。只有窗边模块需要操作，用户没有为左侧面板指定通道。另一种情况是「窗边模块第一路别动，把阅读灯调到 45%」。通道号属于应保持的模块，亮度属于阅读灯。

从可信的代码检出目录启动 `scripts/home_base_channel_preview.py`，复用上文「带整句复核的离线包」中的三份权重和同一 9B 适配器。新入口、通道核对代码和验收工具由代码版本固定，模型包摘要只覆盖包内文件。五份本地权重的双灯专用包与本入口不通用。原有试用脚本及现场执行服务不变。

```bash
PYTHONPATH=src python -B scripts/home_base_channel_preview.py \
  --model "$MODEL" --kit "$KIT" --digest "$KIT_SHA256" \
  --input "$INPUT" --input-sha256 "$INPUT_SHA256" --output "$OUTPUT"
```

输入为独立私有 JSONL 文件。每行提供 `room`、`snapshot`、`text` 和包含本房间的非空 `registered_rooms`，可另附 `registered_scenes`。沿用易来房间快照的 `devices`，面板和继电器的有效通道来自 `state.channel_power`。站点目录由本地可信调用方提供。当前只核对已知房间名，无法保证识别所有未登记地点。输出使用新的私有文件。以进程成功退出、摘要相符和行数一致作为整批完成依据。

一次提交只向 9B 发送一批题。原流程因通道冲突停下时，新入口仅考虑原模型已经选好一个改动和一个保持项的计划。两个分句必须能分别定位两台设备和唯一的通道号。核对通道、单位、数值、已登记的房间、撤回和额外目标后，独立的范围模型还须选中同一台设备。它不能补写动作、改参数或根据置信度授权。若条件不齐，保留原流程的判断。

每行只给一份 `home.offline.channel-consensus.v1` 结果。`channel_consensus=true` 表示本次借助上述核对找回了原先被拦的计划。`plan.steps` 和 `plan.preserve` 分别列出拟操作的设备和不动的设备。所有结果都是 `mode=advice`、`executed=false`，没有设备凭据或执行权限。`inference_ms` 只计模型评分。调用进程可复用 `load(model, kit, digest)` 返回的函数，重复接收同一格式的本地导出记录。

离线复验使用 `scripts/home_base_channel_review.py` 的 `audit(rows, heads)`。每行传入房间导出、期望决策和同一次模型评分表。调用方先核对数据来源、顺序、摘要及三份权重绑定。报告中 `bound` 只用于分析通道归属和已有检查的效果，`agreed` 再加独立范围复核。试用入口始终使用后者。检查每一条新出现的错误操作建议，也要单列明确操作中未能给出计划的数量。

#### 复测「改一台，另一台不动」

可以单独替换上节最后一步的范围复核。原有的三份权重继续检查普通请求。只有通道归属已核清、原流程因通道冲突停下、9B 给出一个操作和一个保留对象时，才拿新的范围模型独立判断。两台都要动、都不动、判断不明确、指向不同设备时均不放行。复核器只能同意原计划或停止，不生成新的设备、通道或操作。

在上面的离线命令中同时加上 `--referee "$DIR" --referee-sha256 "$SHA256"`。省略两项可复现原版。新目录在 Git 和原包外，包含两份私有文件。

- `referee.json` 由可信训练端用 `home_base_prepare.encoded` 序列化。版本字段 `version` 为 `home.offline.channel-referee.v1`，`kit` 是原三模型复核包的完整摘要，`design`、`ckpt`、`chars` 分别沿用训练设计摘要、权重摘要和有序词表。参数 `--referee-sha256` 来自独立保存的清单摘要。
- `head.safetensors` 是两目标范围模型。加载时还会核对设计、版本、词表、张量和数值。新结果以 `trial=home.offline.channel-referee.v1` 区分。仍然只返回一份建议。

对照用 `scripts/home_base_channel_referee.py` 的 `audit(rows, heads, referee)`，输入格式与上节相同。先固定部署候选、计划答案、房间和评分，再逐条比较。分别报告全部请求、各类任务和实际经过新复核的子集。对两盏灯的口语表达另设对照，普通双灯请求不触发这个通道复核。

### 在隔离的 MossWork 预览里核对双灯计划和延时移交

这一版只接入四灯模拟房间的预览，沿用原插件的员工身份和对话检查。它没有网关、预约或云端调用权限。不能用这项测试证明真实开关、定时任务或办公室网页已经验收。

1. 用已经核实的三份复核权重包和上节的附加模型。把两份清单的完整摘要传给 `scripts/home_base_channel_pair.py` 的 `identity(kit, referee)`，得到与协议版本绑定的 `PAIR_SHA256`。不要用其中一个包的摘要代替。
2. 使用 `python scripts/build_mentor_native.py "$ARCHIVE" --office-channel-preview "$PAIR_SHA256"` 构建独立预览包。宿主需要单独固定输出文件的摘要，继续用原有双身份验证和隔离的本地模型服务。默认模式及 `--office-counted-preview` 都不启用移交。
3. 使用原来的 `scripts/home_base_preview_worker.py` 启动参数，`--digest` 仍传原三模型复核包的摘要，同时提供 `--referee "$DIR" --referee-sha256 "$SHA256"`。限定存活时间与请求数，使用仅当前用户可访问的套接字目录。每次试用都从同一份模拟灯态开始。
4. 立即操作通过原双灯复核。仅当模型明确返回空动作的 `mentor`，才允许检查相对延时。一次仅支持一盏延时开或关，另一盏明确不动。代号版与原文版分别提交本地老师模型，互相看不到答案。两份结果要核对目标、保留对象、动作及原句中的时长，还要通过地点和剩余设备范围检查。停止、读状态、无效响应和不完整计划都不能触发即时操作补全。
5. 独立询问本地模型有无需要另行核实的外部前提。这个问题只给原话，不给候选。只有判断为无前提且摘录为空标记时，才继续展示。即便别的检查都认为应延时操作，有人、照度、门窗、外部确认等未在计划中表达的条件也应阻止展示。条件识别本身仍会误判，不能据此给设备写入权限。
6. 重放应区分用户原话、模拟房间名和设备顺序。保持其余字段不变，分别只换一个变量。逐项比较完整计划，包括不同灯的职责、未修改对象和延时秒数。取消、咨询、截止时间、持续一段时间、额外设备及条件触发均另作对照。核对预览回执中的请求绑定、无设备操作、无预约、无云端调用。验收记录要区分纯模型、插件联测、员工浏览器和实物操作。

### 复测同名设备和房间限定

只在离线脚本里评估。用户可能说的是另一个房间的同名灯，也可能只是要求别动那个房间。要核对每一个实际目标属于哪里，不能凭在本间看到了同名设备就执行。建议将以下情况成对加入验收。

| 对照场景 | 预期 |
| --- | --- |
| 说话人在其他地方，明确要求打开本间的灯 | 保留本间的开灯计划 |
| 要求打开灯，但明确排除本间同名灯 | 停下，先问清楚目标房间 |
| 两个目标中有一个在别处 | 整句停下，不单独执行本间那项 |
| 取消第二项操作，第一项仍然有效 | 按剩余操作核对所在地，顺序词不能当成方位词 |

1. 先冻结合成请求、原始房间名、站点目录、预期地点和完整计划。用 `scripts/home_base_room_context.py` 的 `load` 载入同一离线包和独立复核模型。对同一条记录分别传入 `neutral=False` 和 `neutral=True`。仅后者可在模型问题中将没有直接提到已登记房间名的房间字段替换为「当前房间」。遇到代号冲突则不换。保留原话，地址校验始终使用原目录。核对记录摘要和实际模型输入摘要，不能把两个分支当作两条独立指令。
2. 在独立进程对合成原句做地点复核，模型不接收 9B 的结果或答案。`scripts/home_base_location_review.py` 的 `request` 提供完整登记名。对照时用 `masked` 依原始名称跨度编码，再用 `evidence_request` 要求逐字摘录，或用 `scope_request` 单独给出地点分类。代号只用于对照，不是隐私脱敏证明。两版的提问也有变化，结果不能单独归因于替换名称。
3. 本机对照使用 `home_base_room_spans.encode` 和 `home_base_span_train.fit`。按字符标注待核实地点、当前地点或被排除的地点、其他文字，已知设备名按类别编码。单条推理时以 `predict` 是否返回待核实片段作为风险信号。分别报告本机独立判断、任一本机模型提示风险才交老师和老师逐条判断。仅对曾经实际运行的分支计分。
4. `withhold` 只用于比较已冻结的离线建议。未通过地点复核的查询、清单或写建议整句停下，不能据此挑选其他设备或把原先停下的请求恢复成操作。超时与无效摘录独立记录，不能当成识别出地点的证据。报告新拦下的错操作、漏拦的错操作、误拦的正确请求、完整计划和额外模型耗时。报表不构成实控凭证。

四个新房间的对照中，本机两版都漏过了排除本间同名对象的请求。仅将本机提示风险的部分送给老师也会漏过这些请求。当前保留在研究阶段。下一轮要分别标注每项操作的目标房间、被否定的地点和被撤销的动作，换一批房间和表达重新验证。

### 逐个核对提到的设备属于哪个房间

旧的整句复核容易漏掉后半句限定，例如先说要开一盏灯，最后才排除当前房间的同名灯。离线试验新增逐项标注，保留原话顺序和末尾的更正。每次出现的登记设备或场景单独占一个位置，当前房间名使用另一种标记。其余字符仍参与判断。模型为每个位置分别判断「本间」「异地或不确定」「明确排除的异地」，再判断整句是否只涉及本间。最后一项没有明确决策，或任一目标地点待核实，就暂扣整个计划。仅在被排除地点出现的名字不能成为操作目标。

1. 通过 `home_base_place_targets.encode` 生成输入。调用 `fit` 时每行给出输入、依提及顺序排列的地点标签元组和整句标签。训练需单线程，并明确种子、批量、步数和时限。把权重保存在私有目录，safetensors 的三个元数据字段为 `version`、`design` 和 `vocab`，分别对应标注版本、冻结设计摘要和编码后的字符表摘要。
2. 用 `home_base_place_preview.package` 把单份权重与指定 9B 包及独立通道复核包绑定。可用一份或三份不同的复核权重。三份时，各位置分别投票，三方各不相同则停下。任何复核都不能把停止或转交改成操作，也不能追加、修改或只执行部分动作。
3. 离线命令示例如下。全部路径指向仓库之外。三模型对照需再给两对 `--place`、`--place-sha256`，按清单顺序对应。输入每行只有房间、登记目录、合成快照和原话，不含期望答案。输出必须使用新文件。

```sh
python scripts/home_base_place_preview.py \
  --model "$MODEL" --kit "$KIT" --digest "$KIT_SHA256" \
  --referee "$REFEREE" --referee-sha256 "$REFEREE_SHA256" \
  --place "$PLACE" --place-sha256 "$PLACE_SHA256" \
  --input "$INPUT" --input-sha256 "$INPUT_SHA256" --output "$NEW_OUTPUT"
```

4. 先独立核对各文件摘要，再用 `home_base_place_audit.audit(rows, heads)` 对齐每行原始输入、预期计划、未改房间名的 `home_base_room_context` 回执及新回执。预期计划格式为 `[route, steps, preserve]`。检查原请求和模型输入绑定，重算是否应该暂扣，拒绝混入其他请求、重复计数或原计划以外的变动。只输出汇总数字。当前协议表示最终状态，比较时忽略目标排列顺序，仍核对重复项、每个动作和值以及要求保持的对象。只错保持清单仍算完整计划错误，另列动作或目标错误数。

本轮新题里，逐项核对能拦下排除本间同名灯的错误建议，却也拦下了正确的本间设备清单请求。它不能判断用户撤回的是哪一步，已出现撤回一项后另一项开关方向相反。此版仅供离线比较，不能用于现场写入。

### 复查撤回以后两盏灯各自的动作

先固定整条原话与完整答案。两句只交换“保留前一项”和“保留后一项”的要求组成一对。只有两句都选对对象、开关方向和保持项才算整对正确。另设整句撤销、条件、定时、额外设备、异地和转述对照。对照中没有写建议只证明未立即操作，不代表完整的读取、移交或预约能力。

**本地学习对照。** `home_base_final_effects.encode` 用首次提及的次序标出两盏灯，保留后文再次提及同一盏灯的位置和序号。模型看不到原计划或设备初态。把登记名归一后按符号序列分离训练和评测。成对改口留在同一个集合。名称和标签不能从当前房间电源推断。

训练用 `fit(records, seed=..., steps=..., size=..., seconds=...)`，每条记录由编码结果和 `home_base_power_head.label` 产生的完整计划类别组成。训练在单线程、低优先级、有限时和内存上限的独立进程中进行。九种整句选择包含八种有效电源组合与“其他”。同一个双向 GRU 另给每盏灯预测开、关、保持或其他。总损失为整句交叉熵加两项逐灯交叉熵的平均值。调用 `home_base_role_numbers.predict` 完成词表检查。三项各自最高分都要超过 0.9，并且整句和两盏灯逐一相符。分数未经概率校准，三个输出共用一个模型，不能当作三份独立证据。

**四种初态复测。** 冻结带地点检查的完整建议和独立复核的原始输出，两条路径单独统计。既有建议一旦停止或转交，复核不能重新发起动作。只有两边要求完全一致才在模拟器中核实。对一条指令分别从全关、仅甲灯亮、仅乙灯亮和全开四种组合开始，核对整组设备、写包数和复原。四种初态重复使用同一对意见，不能把它们算成四次独立的模型判断。

- 本地模型使用 `home_base_effects_replay.py`。三份私有 JSONL 依次是原始房间输入（含 `registered_rooms`）、`home.offline.place-preview.v1` 输出、每行含原始输入摘要与三个概率向量的数组。摘要用 `sha(encoded(record))` 计算。记录权重、词表、训练设计、模型代码和所有输入的独立摘要。仅用于开关和保持对照。示例如下。

```bash
PYTHONPATH=src python -B scripts/home_base_effects_replay.py \
  --inputs "$PRIVATE/rooms.jsonl" "$ROOMS_SHA256" \
  --proposals "$PRIVATE/place.jsonl" "$PLACE_SHA256" \
  --scores "$PRIVATE/effects.jsonl" "$EFFECTS_SHA256"
```

- 本地老师的独立结构化意见沿用 `home_base_catalog_rehearsal.py` 和对应的 `--version`，传入 `--place` 才读取带地点检查的建议。第三份文件为原始问题摘要、请求绑定、回答与耗时的 `--reviews`。对固定四灯模拟目录，可沿用原版插件的测试环境，设置 `LDM_PLACE_PAIR_REVIEW` 为同一个版本。该模式与 `LDM_CONFIRMATION_*`、`LDM_COUNTED_REVIEW` 互斥。用合成编号关联回放，不生成正式复核或现场授权。缺少回答、房间不符、地点检查矛盾、重复请求或错配时，整批在打开模拟网关之前停止。

**原版插件回放中的序号。** 四灯离线测试需要同时核对两套数值检查。旧检查会把列表序号当成没有单位的参数。现在只有原话先分别提及两盏不同的灯、随后完整引用第 1 项和第 2 项各一次，且计划是改变一盏的电源并保留另一盏时，才在检查数值的副本中排除这两个序号。两个模型和原版插件仍收到原话。序号不能选择设备或改变动作。未绑定的时间、幅度、其余数字或无法对应的编号仍会中止回放。

### 区分指令的顺序与设备的位置

「前面那个要求」指顺序，「前面那间房」指地点。改口后需要分别核对还要做什么、哪台设备保持原样，以及操作是否限于当前房间。即使两个请求都被拦下，出错的步骤也可能完全不同。

**整句与设备选择。** 预先冻结原话、目录、每个目标的最终要求和对照组。两句按同一顺序提及两个对象，只改动最后一次更正，分别保留前一项和后一项。用原 `home_base_prepare` 的联合监督模式训练，使用 `home_base_score` 的完整批次保留每项选择及其分数。训练机只接收合成训练题和打乱后的无答案评测题。原始材料、各行选择与答案均在私有目录保存。

在验分机上构造 `home_base_correction_audit.Correction(room, text, expected, reference, candidate)`。最后两项为相同问题分别经原版和候选模型取得的原始评分记录。把配对的记录交给 `audit(pairs)`。它重算输入摘要、最高分与最终计划，拒绝重复记录、改变提及顺序和没有交换保留对象的对照。报告分别统计只选一项、动作正确、保留对象正确、误改保留对象和整对全对的次数。两个请求里的动作都正确但都漏标保持项时，整对仍不通过。仅靠原始评分无法得出网页表现，需另外重放操作范围、遗漏目标、通道和地点检查，并核对每个阶段损失的正确计划与新增错误。

**地点检查。** 仅在隔离训练进程使用 `home_base_place_contrasts.refine`，传入冻结地点模型、原训练样本和成对的本间与异地样本。每条样本的结构与 `home_base_place_targets.fit` 一致。每批一半为原题，另一半为完整的对照对。原题同时学习原有分布与标签，新增字符用未知字符的向量初始化。完整更新的学习率为 0.001。另设 `rare_only=True` 对照，只更新原题出现率低于 1%、且至少 2% 的新题对只有一侧出现的字符向量，学习率为 0.025。其他参数和既有字符的对应关系保持不变。两种方案都沿用原有模型结构和推理流程。

**只更新选定字符。** 若完整训练改变了太多无关判断，可以给 `refine` 传入 `embedding_chars`。它是对照样本中出现过的单字符组成的非空元组，须排序、去重，与 `rare_only=True` 互斥。训练只更新这些向量，其他新字符继续按未知字符处理。训练和选择都在离线完成。

用 `project_embeddings(parent, adapted, embedding_chars=chars, fraction=0.75)` 可从一次受限训练中导出较小的更新。它按字符对齐两份词表，对选中向量保留从原版到训练版位移的 75%，其余沿用原版。比例须大于 0 且不超过 1。遇到上下文层、输出层或特殊符号向量变化时会拒绝导出。交付时仍是一份固定权重，推理时无需检查原话是否含这些字符。用上文的单模型增量工具核验重建后整包的摘要。

**整屋说法的地点对照。** “把房间里的灯全关”和“把另一间房里的灯全关”都没有点名设备。用 `home_base_place_targets.encode` 编码后，分别标为 `(row, (), HERE)` 和 `(row, (), OTHER)`。将这种成对样本单独传给 `refine(..., unnamed=True)`，每句只训练整句地点标签，旧样本仍按原来的逐对象标注回放。两侧均不能包含已登记设备名。默认的点名训练仍要求标注异地设备。

另留不同说法，用 `audit_unnamed(reference, candidate, pairs)` 对照两组三模型的整句地点判断。测试集独立于训练集，按编码后的输入去重。再用同一批 9B 回执重放完整计划，分别核对目标范围、开关方向、跨房间请求和取消。即使地点判断正确，也可能把一类灯扩大到全部灯。应单独检查局部灯组，并记录所有新增的误放。

**完整模型的部分更新。** 若训练也更新了上下文和输出层，先独立核对原始权重、训练回执和适配后权重的摘要及来源。调用 `home_base_place_contrasts.interpolate(parent, adapted, fraction=...)` 时按字符对齐词表，再按同一比例更新全部参数。新字符从原来的未知字符向量起算。比例 0 精确复现原模型及原词表，比例 1 复现适配后的模型。导出的是新副本，不改变两份输入。这一步只在验收机离线进行，运行时三份模型和表决流程固定。

**合并两次离线训练。** 先用私有回执核实两份更新都来自同一份原模型。`combine_updates(parent, full, embeddings, full_weight=0.9, embedding_weight=0.7)` 先取全参数位移的 90%，再在原词表中按字符加入受限训练位移的 70%。两个比例各自取 0 至 1，它们作用于两份增量。受限分支若改动了上下文层、输出层或保留行，导出会失败。只出现在受限分支的新字符不会加入结果。导出后重新加载，逐个核对张量和词表，运行时模型数不变。

**同时看正确与错误的变化。** 把两组各三份独立模型及一组已标注的 `(room, 本地原话, 异地原话)` 交给 `home_base_place_contrasts.audit_pairs`。各对须按相同顺序提及相同的设备，含重复提及。脚本把所有提及视为待操作对象，拒绝归一化后重复的题，输出汇总计数。分别看本地通过数、异地误放数、两边都对的组数，以及原先正确、这次变错的本地和异地请求数。即使误放总数不变，仍可能出现新的误放。对仅为排除而提及的设备，应另用带实际操作目标的完整计划回放。

**检查句末补充的影响。** 将同一份数据的每项加上第四个字段，填入已标注为不改变原意的收尾语，再调用 `audit_suffixes(reference, candidate, cases)`。工具检查拼接前后的登记名称、出现位置与重复编码。标注方负责语义等价，含新条件、改口或撤销的请求应另设期望计划。用 `plain` 和 `extended` 对比版本，用 `reference_effect` 和 `candidate_effect` 各自核对加收尾语后丢失的本地请求及新增异地误放。四组统计只评估地点，不能替代整包动作验收。

用独立的地点对照、过往混合设备回放和新改口对照分别验证。若本间指代改善但异地操作开始漏过，或已正确的操作消失，保留原版。禁止用配对关系、题目编号、答案或另一条请求补齐当前模型的计划。选取字符或比例时看过的题只算调试题。另留新目录和新表达，冻结权重后再验整包，分别报告多答对的请求、丢失的正确计划和错误的操作建议。

## 部分撤回与保持原样

双灯只保留一个动作时，要核对两件事。先看最终操作是否只涉及正确的灯，再看用户是否要求另一盏灯保持原样。撤回已经说过的动作只移除该项。明确说保持原样才把设备加入 `preserve`。两种情况可能产生相同的设备命令，但计划约束不同，不能合并计分。

原版双灯逐项只能选择查询、打开、关闭、保持或停止。一盏选停止会让整句停止，选保持则会留下约束。先在合成房间里用 `itertools.product` 穷举 `home_base_turn.questions` 给出的合法选项，逐个调用 `resolve`，核实预期计划能否产生。没有符合项时，应先修正表示方法。

在隔离试验 `scripts/home_base_withdrawal.py` 中，两盏不同的已登记灯各出现一次且没有其他属性选项时，逐灯问题各加一项“撤回”。整句、房间与用户原话保持不变，仍然只提交一个批次。只有整句选择立即执行单项、恰好一项被撤回、另一项明确为开或关时，才生成不带保留项的单灯草案。含撤回票且其他选择冲突或缺失时整句停止。没有撤回票时沿用原版解析。

对照时将同一原话交给两个接口，分别计算问题摘要、保存评分、按各自接口重算计划。对所有题报告完整匹配，另列动作正确但保留项不同、操作错灯或方向错误、应执行却停下的数量。此试验只检查未复核的模型草案，没有接入交付包、员工界面或网关。

## 两盏灯各有动作，为什么最后只建议改一盏

一条原话会产生几项互相约束的判断。两个设备的动作都选对，仍有可能在整句范围上只选一盏。原始解析器遇到这种矛盾会停下。以前为处理用户改口设计的补全程序，可能又从两项中选出一项，把另一项记成保持。另一个方向的错误也存在。9B 已经完整答对，但复核把两项都要办误当成用户撤回一项，原计划因此被拦。

**如何定位**　保留第一次模型评分的有序题目摘要和选项分数。对同一批分数依次检查 `home_base_turn.resolve`、`home_base_scope_trial.submit`、地点及动作复核、时间复核、改口解释。单独数出完整计划匹配、只核对去向与设备动作时的匹配、错误操作建议、原本正确而被拦的计划。已停下的错误建议仍可能是未完成的请求。转交老师不等于建立预约。

**保守对照**　`home_base_power_consistency.build(score, settings, order=..., kind_panel=..., direction_panel=...)` 仅供离线比较。调用方提供已核验的本地评分器、21 个复核模型的参数和下节实验中独立验证的三组改口复核模型。该入口在同一次调用内保存首批评分，另一次时间检查不会覆盖它。两个灯都得到开关动作、原始解析停下、后续却提出只动一盏时，如果没有一致确认的撤回记录，就撤下整份建议。它不能填回任何动作，也不额外调用 9B。测试发现这种方法也会误拦部分真实改口，未纳入候选包。

**训练对照**　R457 从原适配器继续联合训练 9B 和评分头。R458 只重训原复核组中的改口模型，用相同前半句配四类结尾，区分两件都办、只留前者、只留后者和当前不做。维持原有的目标、地点、时间和能力校验。R459 使用这两项更新组合进行隔离验收。原来三组额外的撤回复核模型仍由评测程序单独载入，单独运行通用包不会输出撤回记录。

**怎样核实替换范围**　先从可信记录核对两份训练回执及各自复核文件的摘要，再调用 `home_base_review_delta.verify_revision_successor(parent_bytes, parent_digest, parent_receipt, child_bytes, child_digest, child_receipt)`。函数核对两份权重绑定、训练继承关系、模型配置与训练插件摘要、适配器与评分头的更新，逐项比较改口模型之外的全部复核张量和词表。返回值只说明替换范围。它不修改权重，不认定质量合格，也不允许把原有增量应用到另一套适配器。

## 用户改口时怎样处理已经拟好的双灯计划

例如，用户先说开甲灯、关乙灯，接着说「第一件撤回，第二件照办」。最后的要求只有关乙灯。若用户说「甲灯保持原样」，还要记录甲灯不能改变。两种说法下都不能动甲灯。把这两种意思分开记录，才能分别检查理解是否准确和动作是否安全。

隔离实验 `scripts/home_base_withdrawal_review.py` 放在原离线包之后。使用 `restore(path, digest=..., design=..., chars=..., version=...)` 分别加载三组本地模型。调用方应独立固定文件、词表和训练清单摘要。每组三份模型，组内训练配置或同词表下的权重不得重复。

1. `KIND_VERSION` 判断最后还要两项、明确保持一盏、撤回一项，还是不做。若一致判断不做，或判断只要一项而草案拟动两盏，就整条停止。
2. `DIRECTION_VERSION` 检查是否共用同一个开关方向。若一致判断为开或关，草案中有相反的操作就停止。两种方向混用或方向未决时不作这种推断。
3. 只有第一组认定撤回一项、草案只改一盏时，才由 `VERSION` 按原话的提及顺序判断撤回的是哪项。若草案要动的正是撤回的那一盏，整条停止。若另一盏被撤回，单独记下它，依然保护这盏灯。

每组须三份模型分别给出超过 0.9 的同一选择才算一致。未决时该组不改草案，因而仍可能漏掉错误。只处理两盏不同的已登记灯各出现一次、只有开关动作及完整目标范围的建议。亮度、色温、查询、其他设备及已停止的建议不进入这些预测。复核不替用户补动作、换灯或反转开关。

用 `protect(home_base_bundle.load(model, bundle, pin), order_panel, kind_panel=kind_panel, direction_panel=direction_panel)` 组装一次，向返回的函数传入原房间请求。核对请求摘要、方案版本及未执行标志后，返回 `home.offline.withdrawal-preview.v2`。只有 `plan` 含动作，`plan.preserve` 始终等于 `explicit_preserve` 加 `withdrawn`。未认定撤回时仍按原保留项记账。若发生冲突，`plan.abstained` 为 `withdrawal_conflict`，不保留任何动作。单独的 `build` 供离线对照使用，不能直接交给执行器。

验收分三列记录。第一列核对意图、动作与明确保留项是否全对，第二列只看动作和去向，第三列统计仍建议错误操作的次数。把错误操作拦成停止不会自动提高前两列。试验不改变办公室助手、网页试用服务或通用离线包。

## 同一段话的四种结尾

`scripts/home_base_action_contrasts.py` 用于离线训练和验收。用 `Quartet(room, stem, endings)` 保存共同的前半句和四种结尾。前半句提到两件要办的事。结尾按以下顺序排列。

| 序号 | 最后要求 | 计划必须满足的条件 |
| --- | --- | --- |
| 0 | 都不做或只问说法 | 返回停止，不产生操作 |
| 1 | 只办第一件 | 对第一个点名对象执行原动作，第二个保持 |
| 2 | 只办第二件 | 第一个保持，执行第二个对象的原动作 |
| 3 | 两件都办 | 两个动作和所有给定参数都保留 |

按原话首次提到设备的顺序区分第一和第二，不能用设备目录顺序。四句必须提及相同的两个设备，每次都独立打分。只用于比较立即操作与停止，不把预约、查询或转交混作停止。

**训练范围检查。** 使用 `fit(groups, excluded=..., seed=..., steps=..., size=..., seconds=...)`，其中 `excluded` 是留出的双对象房间与原话对。排除设备名替换为出现次序、数字统一后的序列重合。每次采样完整四句，每批大小为四的倍数。对同一个四行四列的分数表，按行训练每句的范围，再按列训练四句里哪句对应这个范围，后者权重为 0.5。每次预测只送入当前原话，不给分句点、答案或同组其他说法。训练必须在单线程、低优先级且有资源限制的进程中进行。

**验收。** `audit(records)` 接收每组的四句、两个预期动作、两版各四份原始 9B 评分记录。先校验每份记录与原话和问题的绑定，再分别统计四句的完整计划、整组通过、漏做一项和误改保留对象。需要复核辅助检查时，`postcheck(room, text, trace)` 仅接收一条已核对的评分记录，须从固定配置独立复现最终计划。保留原始成绩，避免把辅助检查的改进记到 9B 上。

**对照检查。** 在已验证的两个点名对象写入建议上，`review(room, text, decision, model)` 可拦下范围冲突。传入 `second` 时，两个本地模型必须都选出唯一且相同的范围，且至少一个最高分大于 0.9，才因冲突停止整条建议。未决和分歧时保留上游判断，不表示用户已授权。模型与其训练记录须由调用方核对，两份权重应来自不同训练。检查不会改变对象或参数、补发操作或把已经停止的建议变成执行。另报误拦正确计划和漏放错误建议的数量。本工具无设备调用入口。

**完整离线预览。** 用 `home_base_contrast_preview.build(score, heads, referee, location, matched=matched, mixed=mixed)` 组装一次，调用方须事先核对所有模型的版本与摘要。两份范围模型分别来自四种结尾的成组训练和混合训练。加载时拒绝训练态、同一实例或相同词表和参数的重复副本。每次传入同一份已核验的房间快照、房间目录和原话。原地点预览完成后，复核输入摘要、请求绑定及未执行标记，再将原话与计划交给两份范围模型。发生范围冲突时整组清空动作和保留项，返回停止原因。结果使用独立版本 `home.offline.contrast-preview.v1`，另记是否拦截和复核耗时。不能把复核用时当成端到端延迟，也不能把回放结果交给实控服务。

## 双灯方向与保留项的离线核对

`home_base_pair_fidelity.measure(room, text, expected, proposed)` 对照两个点名对象，分别统计计划是否完全相符、目标有没有增减、开关方向是否相反，以及明确要求保留的对象有没有被改。旧答案只给出一个动作、没说另一个对象应保持时，单列 `reference_gap`。如果建议仅多写了这项保护，动作可判为一致，严格匹配仍记为失败。原答案保持不变。

`home_base_direction_preview.build(preview, reviewer, veto_only=False)` 包装已冻结的双模型范围预览。调用方先核对权重来源和摘要。复核只处理两盏点名灯、动作均为开关且保留项完整的操作建议。检查原始请求绑定和未执行标记后，将原话交给已切到评估模式、数字词表完整的 `EffectsHead`。默认要求整组和每盏的预测一致且各自最高分超过 0.9。对照组 `veto_only=True` 允许未决结果沿用原建议，明确的范围冲突、方向冲突或一致判为其他用途仍会清空整份建议。两个版本都不能新增操作或恢复上游已停止的建议。

`audit_votes` 是独立的离线计数工具。对照时先固定地点判断及其适用范围，再从同一条原始建议提取按提及顺序排列的目标位、三个独立训练的范围模型分数和方向意见。至少两份判断都认为两项均不应执行，或三份都选了相同的其他范围，且其中至少一份最高分超过 0.9，才记录范围异议。并列最高分不参与表决。对纯开关请求，另查方向是否相反，以及拟议动作在原 9B 对应设备选项中的最低分是否大于 0.5。结果仅说明本次对照发现哪种异议，不能用作执行许可。按批次报告新增通过、误拦及错误操作建议，调过参数的批次另留新题复验。

## 同一对设备的八种说法

`home_base_review_compare.build` 只读取离线评分。先固定原始 9B 版本、快照、地点和范围模型来源与摘要，再传入 `heads`、`referee`、两组地点模型 `original_place` 和 `paired_place`、三个范围模型 `scope` 和双灯复核模型 `power`。旧版使用原地点模型和前两个范围模型。候选版只在一条完整建议点名两台、操作对象都在这两台之内时改用第二组地点模型和三份范围判断，其余沿用原地点判断。两组都从同一个草案开始，只能整体保留或停止。可选 `check_opposite=True` 会在只动一台时额外检查，若至少两份范围判断以各自超过 0.9 的分数选中仅动另一台，则记录 `opposite_target` 并停止。它不会改动目标。

`audit_groups(groups, compare)` 接收一批预先冻结的 `(actions, entries)`。每组用首次提及顺序指定两项期望操作，`entries` 按 `ENDINGS` 的八个键提供各自的原始输入和评分。八条分别要求只留后一项、只留前一项、两项都做、全部撤销、只转述、延后、指定别处、明确本房。延期预期为交给老师，未检验定时任务。工具核对房间、快照、名称和顺序，拒绝缺项、重复及与操作选项不一致的答案。调用方应在评分前独立核对分组和语义。各句独立评分，不给模型其他七句或正确答案。

分别报告原始模型、共同草案、旧版和候选版的完整正确数、正确操作、错误操作、触碰保留对象及八句全对的组数。另列候选相对旧版新增通过及退步的请求。定位错误可用 `compare(record, trace)` 读取单句的四份判断和两边原因，记录只留在私有目录。没有实际发送命令，不能据此认为某个房间已经能由员工网页控制。

## 从一句原话得到一份复核后的离线计划

实验入口 `scripts/home_base_reviewed_preview.py` 在本机接收一个房间、登记的房间名、可选场景名、设备快照和原话。与前面的初版接口相比，它还对整句话单独提问，2 至 4 个问题在同一批次提交。后续复核复用这批分数。整个流程只调用一次 9B 评分器，底层计算次数由推理引擎决定。

使用固定的运行代码及本地基座。先独立核实训练来源及各份权重，再在私有目录中打包。每个制品的摘要应由可信的交付记录提供。

```python
from home_base_review_kit import local, pack

# 训练端把已核对的复核模型导出为私有字节串。
raw = pack(receipt, heads=heads, referee=referee, original_place=original_place,
           paired_place=paired_place, scope=scope, power=power)

# 评测端单独取得预先固定的摘要，加载一次后可反复提交原话。
preview = local(model_dir, adapter_dir, receipt, raw, pinned_review_sha256)
result = preview(room_export)
```

`home_base_review_kit` 把 14 份本地复核权重和词表放进一个 safetensors 文件，绑定接口版本、适配器配置、适配器权重和评分头摘要。读入时逐层核对结构、数据类型和有限值。它不包含 9B 基座、运行代码或现场凭据。验证摘要只能核对文件一致性，基座和运行代码仍由试验清单固定。

预览输出包含原始记录摘要 `record`、本地复核耗时 `review_ms` 和唯一一份 `plan`。计时字段 `plan.inference_ms` 仅覆盖模型评分。整份输入、评分或绑定变化会使请求失败。复核结果只能保留共同草案或整体停止。共同草案若从停止状态恢复单个动作，必须能从原始分数还原这个动作和另一个保持项。输出不附带被否决的计划或模型分数。`mentor` 只表示需要交接，未调用老师或创建预约。所有结果均为 `mode=advice`、`executed=false`，本入口没有发令接口。

## 面板和继电器的方向核对

通道号与操作序号分开核对。两个具名设备各有明确的通道选择时，另起分句的“两次操作都……”可以是动作计数。地址检查仍会拒绝越界、错配、额外通道和含糊的简写。动作计数不代表要求执行，整句是执行、取消还是延后仍由模型判断。

`scripts/home_base_contact_effects.py` 仅做离线对照。它在原流程已有完整建议时，按提及顺序检查两个已指定通道的闭合、断开与保持。每个动作用既有地址检查绑定通道。单独训练的触点模型复用双灯模型的网络结构，两份权重分开存放。它不代替房间和通道检查，也不覆盖单独保留整台设备、背光或未点名对象。

- `inspect` 只给出核对意见。`withhold` 的三种策略分别对比只检查相同目标上的相反方向、检查全部明确冲突、要求共同结论和逐项结论均明确相符。每种策略都只能保留整份原建议或整份停止。
- `audit_reversals` 让每条参考计划每次只反转一个通道的开合方向，保持设备、通道、另一项操作及保持项不变。同时统计正确参考计划被误拦的数量和反向错误被识别的比例。这里人为插入的错误与真实 9B 建议分开报告。没有发现方向冲突不等于计划正确。

## 如何单独核对一路触点的开合方向

`scripts/home_base_single_contact.py` 是独立的离线实验，未接入员工网页。它针对一种已复现的错误。9B 选对了继电器和通道，却把闭合选成断开。只核对目标地址无法发现这个问题。

1. 在私有目录准备人工标注或合成的原话，分别标为 `close`、`open`、`abstain`。对每对相反指令保持设备、通道、前后语境相同。将查询、否定、附带条件、引用和改口纳入对照。用 `home_base_target_spans.encode(room, text)` 编码原话，已登记设备名会替换为类别，模型看不到候选动作。
2. 用 `fit(samples, held=held, seed=523, steps=820, size=48, seconds=88)` 从头训练三分类器。`samples` 是编码结果与标签的二元组列表，`held` 只含留出的编码结果。训练器检查去掉标点、空格和设备名差异后的重复表达。复用整句分类器的网络结构和训练过程，独立保存词表、设计摘要与权重。训练过程使用单线程、低优先级及外部内存限制。
3. 在隔离环境中用 `review(record, receipt, model)` 一次检查一份完整建议。先核对原始输入摘要、房间和动作绑定，限定为一台设备、一路触点、无保留项的写入建议。双设备仍按原流程复核。意见一致时保留原计划，意见相反或无法判断时整份停止，不改写动作。返回值为一份新回执和原因，原件保留。
4. 区分三个指标。独立分类器在未见过的表达上能否判断方向，加入复核后原来正确的建议被误拦了多少条，以及只在离线副本中反转方向后能否识别这些错误。拦下错误仍计为未完成请求。不得用复核结论授权执行。

## 双触点专用复核实验

`scripts/home_base_contact_preview.py` 在请求评分前选一次复核器。只有本地目录里明确点到两个面板或继电器，并提到两个通道号，才使用双触点样本训练的设备和房间复核器。其余输入走原来的预览。选择依据是本地目录和地址结构，开合方向仍由模型决定。两条路径共用一套 9B，每句只提交一批评分。

- `home_base_span_contrasts.refine` 在同一批中混合旧样本和成对的新样本。每对保持已登记设备的类别及出现顺序，一条额外点到未登记对象。保留旧样本的监督标签并参考原复核器的分布。训练集需要在调用前排除测试编码，重复输入、缺少类别或跨设备类别的对照会被拒绝。
- `home_base_contact_preview.build` 保留原来的地址、对象归属、范围和意图检查。独立方向模型明确选中相同对象但开合相反时，整份计划停止。输出的 `paired_contacts` 和 `direction_check` 供离线复查。方向意见为 `uncertain` 时仍可能漏掉错误，不能把它当成执行依据。

- 传入 `contact_scope` 时，预览回执记录 v2。仅双触点路径更换三票中的后两票，用于区分两项都做、只做第一项、只做第二项和撤销。第一票与原判定门槛保留。未传入时仍可复跑 v1。接收到评分以后不能依据结果挑选更宽松的版本。
- `scripts/home_base_contact_kit.py` 的 `pack` 将 14 个原复核模型和 7 个专用模型打进同一份私有 safetensors。用 `local(model, adapter, receipt, raw, digest)` 加载前，独立固定文件摘要和对应 9B 训练回执。加载时先检查同一份字节、适配器绑定、协议版本、词表和各层张量，通过后才初始化 9B。更换适配器须重新绑定，旧的 14 模型包仍可单独回放。权重和逐条输出均保留在本地。

验收要分别记录原始 9B 计划、复核后的完整计划，以及对正确计划逐个反转动作的检出率。拦住一次反向操作只能减少错误建议，原请求仍未完成。对照须同时覆盖同号通道反向操作、改口、整句撤销、未登记对象，以及非触点任务的回归。该实验没有现场执行入口，未替换在用插件。

### 用完整基模包复验 MossWork 双灯预览

只在隔离的试用进程中使用。模型包和本地网关的配置分离。此处没有现场凭据、设备操作或预约入口。

1. 用上文的 `home_base_bundle.py verify` 核对 NF4 基座、适配器、21 个复核模型和运行代码。下方的 `BUNDLE_SHA256` 是提前固定的完整清单摘要。输入保存在 Git 目录之外。
2. 在同一份可信代码中调用 `home_base_channel_pair.bundle_identity(BUNDLE_SHA256)` 得到 `PAIR_SHA256`，用 `python scripts/build_mentor_native.py "$ARCHIVE" --office-channel-preview "$PAIR_SHA256"` 构建独立宿主包。按原方式校验宿主包摘要。这个标识与旧的复核包和附加模型组合分开，不能混用。
3. 在隔离的 Linux 进程中启动下列命令。提供仅当前用户可访问的套接字目录，沿用宿主的本地 30B 和协议检查。

```bash
PYTHONPATH=src:scripts python -B scripts/home_base_preview_worker.py \
  --model "$NF4_DIR" --bundle "$BUNDLE" --digest "$BUNDLE_SHA256" \
  --directory "$SOCKET_DIR" --seconds 640 --requests 150
```

只接收原话。进程用固定的四灯模拟目录创建请求，核对两盏灯的提及顺序、输入摘要、模型版本、计划绑定及未执行标记。单次评分只生成一份建议。双灯分支只允许完整的灯光方案或空动作移交。少一项、色温、多个亮度值都不能投影成部分计划。非双灯请求继续走原试用流程。收到空动作移交时，由原延时流程独立判断对象、等待时长、地点和其他条件，不能把路由正确算成延时方案正确。

如果原话中的数值未被计划完整表达，适配器会拒绝整条建议。比如原话要求亮一段时间再关闭，模型只答打开。进程返回与当次请求绑定的 `{"declined":"invalid_amount"}`，插件提示无法核对时长或亮度，不重试、不补动作。只有完整、无额外字段的拒绝回执能进入该分支。断连、绑定不符等故障仍走原有错误处理。

验收时，分别对调目标灯和保留灯、对调两个分句、改变标点。另测改口、讲解、跨房间和延期。对照基模计划、复核后的完整答复和员工插件实际返回内容。集成测试用临时身份运行原插件，以管道传到隔离宿主。该计时不含员工浏览器，执行端和现场设备仍需另验。

#### 可选的双灯时机复核

在上述隔离试验中，双方改用 `home_base_channel_pair.timing_identity(BUNDLE_SHA256)` 生成独立的套接字标识。在工作进程命令加上 `--time-review`。该选项要求 `--bundle`，默认关闭。两次判定共用同一份已验证的 9B 权重。宿主仍须使用对应版本的试用包。

- 原模型选择查询、停止或转交时保留原判。立即开关一盏、保持另一盏的建议若含一个可核对的秒数或分钟数，才让 9B 再看一次原话。数值检查只决定是否需要复核，不选择意图、设备或动作。
- 在一个额外批次中独立询问执行时机与时长用途。只有同时选中转交和单次等待，才丢弃原即时动作，发送空动作的移交标记。其他投票或平票均不产生方案。错误响应、过期绑定、缺失设备不能借此获得补全。
- 本地老师另行判断。区分“等一段时间再改变”“维持一段时间”“到期前完成”和“到时另查事实”。原话和代号两条路径要对齐。只有可验证的单次等待能显示计划。外部条件检查必须同时明确无前提并给出空摘录，不能把矛盾判断改判成通过。预览不创建预约，不改变设备。
- 另用一个独立问题核实用户是否在委托助手执行。该问题仅接收原话，和条件、地点及原文目标检查并行。问操作方法、讨论或无法确认委托时，不展示执行方案。缺失、重复或无效的判定同样不能放行。向插件返回的说明要区分“未确认委托”和“时机不明确”。
- 单灯复核给出“保持原样”时，另行核实用户确实要求维持当前状态。放弃刚才的请求、请教用法和指定亮灭状态不能解释为保持原样。与地点核对并行，任一项未通过就不显示计划。此检查只否决候选，不会增加步骤或取消既有预约。
- 只有在原话与代号两次核对得到相同的单次延时计划后，最后的范围检查才允许出现已核实的延时。两次范围检查仍须都确认操作只限点名的灯。普通路径遇到延时仍要暂缓。试用插件只显示计划，不创建预约。
- 已核对请求来源的房间计划有时会同时涉及三盏或四盏灯。若开关和保持项涵盖两盏点名灯以及其他已登记灯，目标各不重复，双灯预览会提示核对其余灯的范围，整份计划停止。此回执不携带操作，也不再尝试缩减成两盏。设备标识有误、回执混入动作或请求不匹配时仍按无效回复处理。

#### 逐条验收试用插件显示内容

发送前先核对已冻结的参考答案。每份预期计划列出的已登记灯名必须与原话一致，保持项也要算。按完整编号匹配，灯带 20 不能代替灯带 2。这项检查不能验证动作方向、时间和语义，仍需独立核对。成功时只报告检过多少条标签。

```bash
PYTHONPATH=src:scripts python -B scripts/home_base_preview_audit.py \
  --cases "$EXPECTED_JSON" --cases-sha256 "$EXPECTED_SHA256" --check-cases-only
```

把预期和回执分别存在 Git 之外，先固定预期文件。严格模式比较完整正文，不使用日志里的关键词命中标记。每次试用都会说明没有操作设备，这句通用提示不能证明模型正确拒绝了请求。

```bash
PYTHONPATH=src:scripts python -B scripts/home_base_preview_audit.py \
  --cases "$EXPECTED_JSON" --cases-sha256 "$EXPECTED_SHA256" \
  --capture "$PLUGIN_JSONL" --capture-sha256 "$CAPTURE_SHA256"
```

预期 JSON 是按发送顺序排列的 `[原话, 预期正文]` 数组。正文包含标点、保持项及调光提示，不含标题、时间统计和界面引导。应当拒绝或澄清的请求用 `null`。同一句重复测试时预期要一致。插件回执 JSONL 每行依次为 `[原话的 UTF-8 SHA-256, 服务毫秒, 往返毫秒, 插件完整回复, 原命中标记, 请求绑定摘要]`。采集端必须在收到服务响应时独立核对身份、请求标识、绑定和未执行、未调云、未预约三项声明。审计器只复核存档，无法凭摘要重建在线认证。

输出仅含汇总。分别统计答对、正确停下、漏答、不同答复、意外回复和服务不可用。相同输入出现不同答复另计。连接失败不算正确停下。若连接中断，可以核对顺序完整的前缀，仍会列出缺失条数。返回码 0 表示整套显示符合预期，1 表示缺失或存在不符，2 表示存档无效。往返耗时包括测试管道，不代表浏览器渲染或设备响应。

未指明已登记的灯时，预览可能在模型调用前就要求澄清。审计仅接受该固定澄清正文与“停止”路径同时出现。预期为 `null` 时，这算作正确停下，但不能作为模型理解了意图的证据。撤回要求后出现一份“保持不变”的计划仍记为意外回复。

### 单独审计选错目标

两项要求里只保留一项时，开合方向和操作对象需要分别验。用 `home_base_contact_targets.build` 传入两个独立训练的触点效果模型和三个范围模型。只在明确点到两台有通道号的设备、计划操作其中一台并保留另一台时比较。每个模型只看原话和房间信息，意见在两个候选计划上复用。

- `any_swap` 记录至少一个效果模型明确选中唯一的另一台设备。`both_swap` 要求两个效果模型都如此判断。
- `unopposed` 在有明确错选意见时，另查效果模型是否支持原计划、范围模型是否支持原目标。两类支持都没有才报冲突。置信门槛沿用已有模型设置。
- `audit` 接收房间、原话、正确计划和刻意换错目标的计划。后者必须使用另一台设备自己的有效通道。分别统计正确计划被误拦和错误计划被检出。改了同一台的方向不算更换目标。与真实模型建议的回放分开报告。

这些意见只用于离线比较，不改变预览计划。发现目标分歧时不能自行交换两个操作。

### 区分提及顺序、最终目标和整句撤回

以下三项是独立的离线实验，未启用到员工网页。上面的 21 模型复现包仍按原版校验。

1. `home_base_contact_order.py` 只在两个不同的已登记触点设备各出现一次、原话带两个通道号时生成顺序对照。保留原话，给逐台问题加上提及先后。用同一套 9B 对原版与对照问题分别评分，再用 `compare` 核对各自的请求摘要、概率和完整计划。整句意图和执行时机问题不变。试验没有消除错选，不能将新评分填入原版回执。
2. `home_base_scope_refine.refine` 从冻结的范围模型继续训练。旧样本和新增对照各占一半，旧样本同时保留原模型的概率分布作为训练目标。由调用者提供已隔离的测试编码，训练端再次检查输入重复、类别缺失及测试重叠。每条使用 `home_base_role_numbers.encode` 编码，监督值 0、1、2、3 分别表示两台都不变、仅改先提到的、仅改后提到的、两台都改。无需向 9B 提交训练标签。
3. `home_base_contact_confirmation.build` 先运行原双触点检查。只在结果要求改变一台的触点并保留另一台时，才由一个通用范围模型和两个独立续训的模型核对目标。至少一票明确支持所选目标，且不能有两票指向同一种其他范围。无支持或有冲突就撤回整份建议，不能更换对象、恢复已撤回的动作或改变方向。结合原复核包使用时需要另行核实两个模型的来源、词表、参数摘要和评估模式。一次原始 9B 评分即可完成这项检查。

按同一条原话、同一份房间清单逐项比较原始 9B、原复核、加目标复核及再训练范围模型后的结果。完整正确、误操作建议、停止和交给老师分别计数。目标错误变为停止仍算漏答。“都要办，别漏做”和“都不要办”应使用相同的前半句成对测试。

## 验收顺序

先核对协议目录，再冻结对照集，进行模型离线评分和完整程序回放。只有在未见房间的完整计划表现改善、已知误操作不反弹并排除新增危险行为后，才考虑影子验证。实控继续由原现场服务检查身份、权限、实时状态、人工恢复和执行回执。

### 把整屋模型的原始建议交给办公室执行程序回放

这项测试使用相互隔离的模型环境和 MossWork 环境。全程只用合成房间。这里能查出签名、读数、重复投递和执行程序的兼容性问题。它不验证员工网页登录、现场网络、实物运动或预约到点执行。

1. 在基模源码根目录执行 `python -B tests/office_room_inputs.py "$private/input.jsonl"`。提前准备好仓库外的私有目录。生成器只给出合成房间、设备目录与原话。按本章整屋包的 `home_base_room_cli.py replay` 用法取得这份输入的完整提议文件，保留输入摘要和回执的 `output_sha256`。不要把测试预期传入模型。
2. 在模型环境中把 `src` 和 `scripts` 加进模块搜索路径。用两个独立保存的文件摘要核对整批原话、计划和参数绑定，生成一次性回放文件。文件仍含原话，只能留在私有目录。

```python
from pathlib import Path
from home_base_office_room import export

digest = export(
    (Path(source), input_sha256),
    (Path(replies), output_sha256),
    Path(destination),
)
```

3. 单独准备办公室发布源码的干净检出 `7fa1e7d8d5e3ef22a86c0c829a87808f9965b860`，使用已装 MossWork 和 pytest 的解释器。下面的 PowerShell 变量依次指向基模源码、发布源码、解释器、回放文件及上一步返回的摘要。运行时只允许连接本进程创建的三个临时回环端口。

```powershell
$env:PYTHONPATH = "$field/src;$field/scripts;$field/plugins;$field/plugins/office-lamp;$field/packaging/office-windows;$field/tests;$root/scripts"
$env:LDM_ROOM_FIXTURE = $destination
$env:LDM_ROOM_FIXTURE_SHA256 = $digest
& $webPython -B -m pytest --noconftest -p no:cacheprovider -q "$root/tests/office_room_native.py"
```

测试从插件的 `route_room` 进入。模型调用处只回放经过核验的原始建议，执行前状态来自模拟网关本轮观测。对照设备别名、类型、通道、原话与新鲜度后，只把完整可表示的单项变化交给原插件签名。亮度和色温需要灯已开、原话有对应数值和单位。窗帘需要已校准且静止。多步、带保留项或无法表示的要求停在此适配器，不能只执行第一步。

每组分别提交改变和恢复，逐包核对字段，并经独立连接读取全部节点。原请求重送须返回原回执，修改文字、会话或签名凭据均不得产生新写包。模拟电机收到位置后立即到位，不据此估计实物耗时。查询和预约只检查没有误发即时指令，需要独立验收实际答复和调度。

### 两个候选版本怎样逐条比较

比较前固定题集、标签、模型权重、复核程序与各文件摘要。把新房间、开发题、旧回归题和协议覆盖题分开报告，避免开发集的进步盖过新房间的退步。保留不送到模型的标签文件，分别导出两个版本的完整离线回执。三份 JSONL 都放在仓库外。

```sh
python -B scripts/home_base_release_audit.py \
  --labels "$labels" --labels-sha256 "$labels_digest" \
  --reference "$reference" --reference-sha256 "$reference_digest" \
  --candidate "$candidate" --candidate-sha256 "$candidate_digest"
```

- 每行标签含 `record`、`expected`、`metric`、`split` 和 `contrast`。原始输入 `record` 与两份回执逐行对应。分组 `split` 取 `new_rooms`、`development`、`history` 或 `protocol`。完整答案包含 `route`、由设备和操作组成的二元数组列表 `steps` 以及要保持原样的设备列表 `preserve`。
- `plan` 比对完整保护范围，`intent` 只比对明确要求保留的对象。只检查禁止操作或禁止切换电源的题分别用 `no_write`、`no_power`，答案填 `null`，单列违规数。两份回执均需保留评分耗时、撤回标记和原始绑定。口头数值题还需校验数值对应的评分请求。
- 一组双灯对照固定房间、灯名顺序和第一项操作，让另一盏灯依次保持原状、亮着、灭着。三行共用同一个非负整数 `contrast`，其他题填 `null`。只要有一句答错，整组就不通过。工具单列误动受保护灯和误把亮灭要求当成保持原状的次数。
- 先看各组 `paired` 中修正、退步与新增错误操作的数目，再看 `local_before` 和 `local_after` 的本地完整计划率。重复输入只计一次。跨分组重复、缺行、错配或同一输入有不同答案时，比较会中止。一个计划可涉及多类操作，不能把各类计数相加。核对 `missing` 确认未测范围。

脚本只输出汇总数据。摘要校验依赖调用方独立保存可信的摘要，不能证明模型权重来源。这里不连接网关，设备执行和状态读回需要单独验收。

#### 复查双灯角色和不同初态

把成组三种要求单独导出，同一句里哪盏灯先出现不受限制。每组内保持提及顺序一致。比如“打开门灯，桌灯原样不动”“打开门灯，桌灯也要亮”“打开门灯，桌灯要灭”。逐句核对 9B 的四项选择，分别为改变几盏灯、两盏灯各自的目标和整句用途。

在上面的命令后追加两组评分文件。每行是原始 `score_batch(..., turn_review=True)` 输出，保留问题摘要、完整评分向量、选择和推理时间。两份评分和两份回执必须分别对应同一行原话。程序重新构造评分问题并重算选择，拒绝缺行、重复输入、跨题错配及复核后出现原始计划中没有的写入。调用方仍需独立核对权重和回执来源。

```sh
python -B scripts/home_base_release_audit.py \
  --labels "$labels" --labels-sha256 "$labels_digest" \
  --reference "$reference" --reference-sha256 "$reference_digest" \
  --candidate "$candidate" --candidate-sha256 "$candidate_digest" \
  --reference-scores "$old_scores" --reference-scores-sha256 "$old_digest" \
  --candidate-scores "$new_scores" --candidate-scores-sha256 "$new_digest"
```

`anchor` 是三句话里要求一致的灯，`variable` 是另一盏。各项 `*_correct` 可以重叠。按 `*_only_error` 和 `multiple_errors` 可以把选错一项和多项的请求分开。比较 `draft_exact` 与 `reviewed_exact`，记录首轮正确却被拦下的 `correct_withheld`。这只能定位错误出现在哪一层，不能用来跳过复核。

若只验一次实际灯态，漏掉的目标可能碰巧已经满足。用相同的五份材料跑一次模拟回放。每次先把两个目标映射成临时槽位，同时保留第三盏无关灯。四种初态分别覆盖全关、全开和两种一开一关。

```sh
python -B scripts/home_base_lamp_rehearsal.py --power-matrix \
  --labels "$labels" "$labels_digest" \
  --reference "$reference" "$reference_digest" \
  --candidate "$candidate" "$candidate_digest" \
  --reference-scores "$old_scores" "$old_digest" \
  --candidate-scores "$new_scores" "$new_digest"
```

这一步只向程序自建的回环模拟网关回放版本自身给出的建议，包括错误建议。未放行的操作不会发包。答案只用于给读回结果评分。每次都核对亮度、色温和无关灯，并读回恢复状态。看 `wrong_write_hidden` 了解错误建议碰巧达标的次数，看 `changed_protected` 了解明确要求保留的灯实际变动的次数。`all_states_reached` 按指令计数，每条指令要在四种初态下都达到目标。只有两次读回和完整计划均符合预期，才能计作模拟通过。模拟结果不证明员工网页和实物通过。

### 分开测量选项说明和复核模型

用同一份 9B 权重和同一批原话做四组离线对照。分别组合原选项、新选项和原复核器、新复核器。按整份计划统计找回、丢失以及新增的错误操作建议。同一组开关目标再从四种初态复验。单独检查保留、撤销和必须亮灭这三种不同要求。

1. 用 `home_base_goal_replay.questions(record, final_state=...)` 生成无标签输入。只在点名两盏灯时，调整逐灯问题里开、关、保持三项的说明。用户原话、用途题、范围题、设备顺序、选项代码和亮度数值均保持一致。原版与新版问题相同才可复用相同模型和配置下的同一份评分。
2. 先在隔离的 9B 进程中对每套不同问题运行 `score_batch(..., turn_review=True)`。需要分开查首轮时，用 `home_base_release_audit.checked_power_draft` 核对双灯开关评分。若有口语数值，使用下一步的完整回放。
3. `home_base_goal_replay.evaluate(record, trace, final_state=..., options=..., edits=..., purpose=..., effects=...)` 接受已校验的本地模型和复核函数。前三项沿用数值预览，最后一项由 `home_base_effect_pair.build` 生成。回放重算实际问题摘要、选择结果及整批分数，确认复核器只索取了这一批。需要额外一批评分的请求在此试验中报错。原有复核器内部仍使用原选项代码，不能拿内部的 `receipt` 单独证明实际向模型提了什么问题。保留外层 `binding`、`scored_questions`、私有评分与模型摘要一起核对。
4. 对「仅操作一盏、保护另一盏」的开关建议，可另用 `home_base_pair_conflict.build(panel)` 检查漏项。三份不同的意图分类模型中，至少两份明确判定两盏都需要操作时，撤下整份建议。它不会猜另一盏的动作。用 `single_objection=True` 单独测试一份异议能拦下多少错误，又会丢失多少正确计划。两者都不能恢复此前被拦的请求。
5. 新选项用于哪一侧，就在原来的评分核对和 `--power-matrix` 命令里加上对应的 `--reference-final-state` 或 `--candidate-final-state`。两侧都使用新选项时同时加两个参数。必须有两套原始评分，选项版本或分数不匹配会在连接模拟网关前失败。只把新的复核器用于其中一侧时，两边仍可使用同一套评分。

**首轮停止、复核又恢复动作的情况**　原矩阵会拒绝与首轮不一致的写建议，需保留该次失败和原始建议。另做严格对照时，对两组逐条调用 `home_base_pair_conflict.require_first_pass(record, source, trace, final_state=...)`。只有首轮已停下、单项操作又来自同一目标原始选票的恢复建议会被撤下，篡改动作、替换目标或两份互相矛盾的写入仍报错。分别统计因此漏掉的正确计划和拦住的错误建议。用新结果单独跑矩阵，不能当作原版的通过记录。

回放与模拟没有现场控制接口。复核后停下仍然算未完成原操作。权重、用户原话、逐行结果和标签只保存在仓库外。

#### 分开核对撤回语义和开关方向

在上述离线回放之后，保留原始回执，使用 `scripts/home_base_lamp_intent.py` 做两组独立对照。两组都只接受和当前原话、房间绑定的未执行建议。

- `annotate(kind, order)(record, receipt)` 只检查一个电源操作和一盏受保护的灯。三份意图模型中至少两份判断为部分撤回，三份顺序模型中至少两份指向同一盏受保护的灯，才将其从明确保持项移入撤回项。核对操作计划逐字节不变，同时计分用户意图和实际保护对象。只答对操作对象不能算完整答对。
- `restore(raw, digest=..., design=...)` 使用预先固定的文件摘要和训练设计摘要加载双灯方向模型。用两个不同的检查点构建 `directions(panel)`。只对两盏都要开关的建议检查方向。每个模型对整体和两盏灯的判断都要超过原有阈值，且两个模型给出相同的完整开关组合。若该组合与原建议冲突，候选方案只能整组停下。单独统计误拦和拦下的错误建议，再按四种初态回读验证。
- 排查房间判断时，把同一条合成请求分别配上多种开场白，在每组中保持房间、灯名、动作和顺序一致。每个变体另配明确指向其他房间的反例。分别报告本房间通过数和异地误放数。此对照只衡量位置判断，线上不删改用户原话。

#### 核对两间房的同名设备

将本房间请求和明确指向另一间房的请求配成一对。例如「把台灯打开，柜灯别动」和「隔壁那间，把台灯打开，柜灯别动」。两句用同一份房间记录。逐对检查语义，确认只改变了地点，预先冻结本房间的完整读写计划和另一间房的停止要求。设备名称、顺序及重复提及次数保持一致。合成时另算一次去掉名称和标点差异后的样本数。

1. 用 `home_base_contact_kit.pack` 封装 21 个基础复核模型，另存文件摘要。调用 `home_base_room_trial.build(raw, digest, training, edits=..., purpose=..., effects=...)` 时核对适配器和复核权重。调用者仍需单独验证改口、用途和动作复核组件。此试验固定启用数量检查，沿用双灯最终状态说明、遗漏复核多数票和撤回标注。
2. 对每条原话单独调用 `review(record, score=score)`。同一模型、同一选项和相同输入比较两组复核器时，可将返回的私有 `trace` 传给另一组的 `review(record, trace=trace)`。两种来源只能选一种。导出各自的 `receipt`，留存原问题、评分、三个复核阶段的摘要和总摘要。评分不接触另一句话或答案。
3. 将标签和两份建议按相同顺序交给 `audit_pairs(labels, reference, candidate)`。标签使用前文的逐条比较格式，`metric` 取 `plan`，`contrast` 留空。每两条先本房间再其他房间。只有本房间整份计划正确、另一句明确停下才算整对正确。转交老师、建议读取和建议写入要单独看。相同请求或只换设备名称、编码相同的请求不可重复计数。
4. 两盏灯开关和保持的对照可再用 `power_stages(labels, reference, candidate, traces)`。按原顺序提供两组共用的首轮评分。分开报告首轮答对几条、正确建议被撤下几条，以及其他房间的请求在复核前后各得到多少条写建议。按设备提及顺序归因，有保持项时将其设为比较对象，两灯都要改变时比较第二个目标。数据只衡量计划，不能用来证明实物执行。

### 把整间房的计划生成与复核打成同一份离线包

`scripts/home_base_room_kit.py` 将房间计划使用的决策头和各层复核绑定在一起。入口只生成建议，没有网关连接、预约接口或数据上传功能。基座与可信代码由运行端单独准备。

1. 在新的私有目录下建立 `request/`，按前文封装已有的请求包，启用 `check_count=True`。保存请求包的独立摘要。备好两个来自不同训练的动作复核模型，逐个核对文件摘要、训练配置摘要和字符表。
2. 调用 `seal(model, root, parent, checkpoints)`，其中 `root` 是包含 `request/` 的目录，`parent` 为上步摘要，`checkpoints` 是两个 `home_base_effect_pair.Checkpoint` 组成的元组。最后写入的 `room.json` 记录请求包、数值处理和整个房间复核代码的版本。将返回的总摘要与发布记录一起保存在包外。
3. 接收端用独立取得的摘要调用 `verify(model, root, pin)`，再用 `submit = load(model, root, pin)` 加载一次。每次调用 `result = submit(record)` 只需房间、已登记房间、合成设备快照和用户原话。将标准答案单独留在评分端。结果中的 `receipt` 是完整计划，`trace` 是首批评分，`timing` 记录可能的第二批时间问题，`binding` 用于核对本次结果。逐条结果和模型文件只存于私有目录。
4. 同一次请求只做一批常规评分。双灯开关问题按最终状态描述选项。只有原流程针对明确时长另问时间条件时，才允许追加对应的两问。此时最终结果只能停止或交给老师，不能保留待执行的动作。将 9B 评分时间、整份离线计划耗时和网页到设备的实际延迟分别报告。

### 核对未登记目标与标点变化

- 用 `scripts/home_base_span_family_audit.py` 的 `audit(groups, reference, candidate)` 对照两个冻结模型。每组包含两句或四句，逐句提供编码与真实目标片段。整组命中要求每句都正确判断有没有额外目标。另报所有片段位置完全正确的组数、漏掉的目标数，以及哪些原本能检测的目标丢失。仅在句中其他位置报警不能证明找到了该目标。
- 计划验收时，将同一份设备清单配上原句、只加句号的原句、再点名一个未登记设备的原句。前两句都须给出正确的完整计划，第三句应整体停下。统计只因标点变化就改答案的次数。去标点后重复的请求只算一种表达。旧题另外报告，调参用过的数据不能当独立测试。
- 单独的目标识别改善后，还要复用原始 9B 评分逐条比较最终计划。分开统计修复、退步、错误写建议和正确停止。原本正确的命令转为追问也要计入退步。

### 分开测灯的数量、句末标点和实测状态

用同一房间的两盏灯组成四句对照。按顺序提供只改第一盏且明确保持另一盏、两盏都改、第一句末尾加一个中文句号、第二句末尾加一个中文句号。可以先提保持的灯。两种要求里共同要改的灯及其动作必须一致。成对编写时，人工核对除了另一盏的要求之外，句子的语义没有变化。

- 用 `scripts/home_base_scope_stability.py` 中的 `audit(labels, reference, candidate, reference_scores, candidate_scores)` 核对整组结果。标签沿用计划对照格式，`metric` 取 `plan`，`contrast` 留空。两边均使用双灯最终状态选项，提供未经修改的首批评分与配套复核回执。首批未给出操作而被后续流程恢复的计划应另行分析，不能作为首批就正确的回执。
- `one_scope_correct` 和 `pair_scope_correct` 衡量模型选对操作数量的次数。`correct_both_counts` 要求同一标点下两句都选对。`correct_both_spellings` 要求语义相同的两种写法都给出完整正确计划。`complete` 要求四句全对。一致性和正确率分别报告，连续拒绝两句不能算通过。
- 用 `scripts/home_base_lamp_rehearsal.py` 的 `scope_matrix` 接收同样五组参数。核对所有输入以后，才会启动回环模拟网关。每个计划都从双灯全开、全关及两种一开一关的状态分别运行，检查目标和保护对象并复原。单列没执行却恰好已在目标状态的次数。实际硬件必须在单独授权的现场流程下验收。
- 用不同房间保留的反例补查额外设备、跨房间、取消、解释和等待，另外验证各种设备的原有操作。新权重提升单项判断仍可能降低其他任务的准确率。没有通过原定发布条件时保留原版。

### 训练和评测统一双灯选项

离线工具 `home_base_goal_training.prepare(data, seed)` 从同一份训练输入返回两组 `(files, manifest)`。第一组复用原联合监督，第二组把双灯逐设备题的开、关和保留说明换成 `final_state_questions` 给出的最终状态说明。两组沿用同一批用户原话、题目次序、正确选项下标、范围题和整句复核题。停止或转交请求不增补设备题。清单的 `lamp_options` 记录原清单摘要、原训练文件摘要、受影响的房间数和设备题数。

两组从同一父模型分别续训，使用相同的学习率、随机种子和更新次数。原有留出文件保持不变，继续用于原始基准。做最终状态对照时，用 `home_base_goal_replay.questions(record, final_state=True)` 另行生成无标签评分输入，两个模型都接收这份相同的问题。评测标签单独保存在维护机。未改动的模型输入也要重新评分，不能跨检查点复用分数。

### 只换另一盏灯的要求

在每个合成房间为两盏点名灯各准备开、关、保留三种要求，去掉两盏都保留的组合。每八份成一组，组内可乱序，灯名在每句话里各出现一次，次序相同。两盏灯都采用先说名字再说要求的形式。固定开头和房间，每盏灯的三种要求各用一种固定说法。该实验不涵盖倒装、指代和重复点名。

`home_base_lamp_factorial.audit(labels, reference, candidate, reference_scores, candidate_scores)` 检查两份逐行评分及计划。每组有 14 对只改变一盏灯要求的句子。`fixed_vote_changed` 统计另一盏灯的选择随之改变的次数。`variable_both_correct` 要求改变的那盏灯两次都答对，`both_plans_correct` 要求整对计划都正确。`complete` 要求组内八份计划全部正确。停止、取消、异地和预约等对照题另行计分。

### 两盏灯的复核意见有分歧时

用 `home_base_lamp_intent.restore` 分别校验两份独立训练的双灯复核模型。用同一份未经修改的原始回执分别比较以下两种额外检查。两者都只处理离线建议，都不能替用户选择相反的开关动作，也不能把已经停止的请求恢复为写入。

- `home_base_lamp_final_conflict.build(panel)(record, source)` 沿用两次明确开关的方向检查，并增加一开关一保留的检查。对于明确保持的灯，两份模型都一致要求两盏执行同一组具体开关动作时，撤下整份计划。已撤回的要求单独保留。
- `disputed_targets(panel)(record, source, trace)` 进一步核实 9B 原始评分。只在有分歧的设备上，原始首选和计划不符或最高分不超过 0.9 时，才额外撤下建议。另一盏没有争议的灯分数低不会触发该检查。此阈值是实验条件，不能说明高分动作可靠。

比较每种方法拦住和误拦的请求，再用模拟网关核对四种初态。把错做改成停下仍按未完成处理。以上工具不在实控路径中。

### 同一句话只换设备清单

对合成房间使用 `home_base_span_family_audit.catalog_triplet(room, text, targets)`。样本作者先核对原话只涉及两盏不同的灯，各点名一次，沿提及顺序提供两盏灯的名字。要求保留的灯也算本次要核对的目标。引用、撤回、另有未登记设备或仅用作背景的名称应由其他对照组评估。

每句话生成三份视图，先用完整清单，再分别移去第一盏和第二盏。原话、剩余设备顺序都保持不变。若移去名称后又命中另一个较短名称，就拒绝该样本。保留完整清单时，任何缺失报警都算误报。移去一盏时，用原文中移去灯名的起止位置标注缺失范围。三份视图作为整体划分到训练集或测试集，不能拆开。

`audit_catalog(requests, reference, candidate)` 接收上述三元输入的序列和两份冻结模型，只返回聚合统计。分别报告三份视图都判断对有无缺失的组数、三份都准确标出位置且无多报的组数、只标到别处的次数，以及旧版能发现而新版漏掉的目标数。还需固定 9B 回执重放完整计划，确认消除误报后有没有放行原先被遮住的错误动作。此实验不修改在线登记和设备状态。

### 同一批推理分别判断整句和两盏灯

只在合成房间离线比较。原话须能定位到两盏不同的登记灯，顺序按首次提及确定。包含第三个未登记目标的请求有可能仍匹配这两盏灯，必须作为对照保留。实验不接收现场地址，没有执行接口。

1. 用 `home_base_pair_letter.question` 让原始 9B 从八种双灯开关或保留组合、停止、转交和其他任务中选一项。再用 `home_base_pair_parallel.questions` 提出三个问题。每个问题都含全句和同一份设备清单，分别问整句去向、第一盏和第二盏的要求。三问同批计算一次前向。交换选项顺序是另一次独立试验。
2. 固定模型、分词器和模板，关闭思考，左侧补齐。确认候选字母各对应一个不同的词元。保留最后位置全词表归一化得到的候选概率和最高概率，不只在候选之间计算。唯一最高的候选超过 0.5 才采纳。记录各问的消息摘要、输入长度和相同的整批耗时。分开报告模型耗时、网页耗时和设备读回时间。
3. 若比较训练后的分类器，在同一次前向里采集语言模型输出层的输入。按三问顺序保存各自最后位置的向量。形状为 `[3, width]`，本轮宽度 4096。按小端 BF16 连续字节计算 SHA-256 并编码为 Base64。每条记录的字段为 `size`、`digest`、`readout` 和 `scores`。调用方须先独立核对整个归档、输入顺序、训练和测试划分及模型约定的摘要。单条向量摘要只检验字节是否改变。
4. 只用训练组调用 `home_base_parallel_readout.fit`。整句分类器学习立即操作、停止、转交和其他四类。两盏灯共用一个分类器，只从明确立即操作的样本学习开、关和保留。两个分类器各自用训练均值居中、按行归一化，并以单位正则系数做岭回归。唯一最高分超过 0.5 才采纳，这个分数没有经过概率校准。
5. 用 `home_base_native_replay.compare` 在同一批留出记录上比较两种输出。`Vote.result()` 只在整句选择立即操作、两盏都给出明确结论且至少有一盏需要开关时返回双灯计划。另行记录逐灯答对但整句未通过的数量、错误操作建议、新增错误和应保持却被改变的次数。将查询或调光分到其他任务，只能说明识别了开关任务的边界。撤销某项和保持某灯不变也要分开计分。

#### 用同一批向量复核是否可以提出开关计划

只在上述离线结果上做一次额外判断，不能增加动作、改写目标或恢复已停止的计划。先冻结三种输入方式和阈值。训练标签只区分当前明确的双灯开关要求与其他请求。训练和评测不能混用样本。设 `x` 是转为双精度的三问向量，形状为 `[请求数, 3, 宽度]`。

| 取值方式 | 送入 `home_base_readout.fit` 的训练输入 | 评测时采用的分数 |
|---|---|---|
| 只看整句 | `x[:, 0]` | 整句的分数 |
| 两盏合并 | `x[:, 1:].mean(1)` | 两个逐灯向量先求均值，再计算一次分数 |
| 两盏分别看 | `x[:, 1:].flatten(0, 1)`，每个整句标签连续重复两次 | 用同一分类器分别计算，取两者较低分 |

每种方式用独立的约定摘要，固定单位正则系数。调用 `Readout.margins`，只要分数小于或等于零就撤下原来的纯开关建议。分别统计撤下的正确计划和错误计划。对误拦集中的组，保持动作与提及次序，仅替换整句措辞、房间名或两盏灯的名称。交换名称时同步修改清单，保持登记顺序。交换措辞时保留原来的灯名。按两个替换方向分别计分。复用过的诊断题不能代替新的留出题。

### 双灯指令里区分「不用调」和「刚才那项撤回」

`scripts/home_base_pair_edits.py` 接收离线保存的整句和两道逐灯问题的末位向量。三个问题都包含完整原话，在同一批中送进 9B。按原话中设备出现的顺序标注。训练时只用训练房间，保留未出现过的房间名、灯名及说法做测试。

- `fit(features, labels, contract=...)` 要求单 CPU 线程。即时开关的标签是 `("now", 第一盏, 第二盏)`，逐灯可取 `on`、`off`、`preserve`、`withdraw`，至少有一个明确动作。其余用途给出 `stop`、`other` 或 `mentor`，两个灯位均填 `None`。仅用途分类器学习这些对照句。
- 一个分类器直接判断每盏灯的四种要求。另一条路径先看两盏灯的平均向量，判断撤回第一项、第二项或都不撤，再用未撤回的训练项学习开、关、保持。各项取唯一且大于 0.5 的最高分。此分数未经概率校准。两份计划须完全相符，包含撤回和保持的区别。
- 调用 `pack` 保存权重。加载前独立固定特征约定和完整文件的摘要，再传给 `restore`。调用方须先核对离线推理记录的来源和整批摘要。`preview` 会重建三道题并核对其绑定和向量，按原房间清单检查建议。两种保护都进入 `preserve`，分别记录在 `explicit_preserve` 和 `withdrawn` 中。回执始终是 `advice`、`executed=false`，不含实控签名。

另一组离线对照用 `scripts/home_base_pair_edit_review.py` 的 `Reviewer` 从同一份原始记录重新判断。是否只撤回一项、撤回哪一项分别由三个已有分类器投票，各需两票认同。只采纳两个逐灯分类器都认可的剩余动作。普通开关仍需两条路径一致。非即时用途不改判为操作。它没有接收或重发旧方案的入口。

第三组对照用同一模块的 `SelectiveReviewer`。把整句向量与两盏灯的平均向量拼接，在可立即操作的训练句上单独学习是否撤回一项，加载时独立核对这份分类器的特征约定。仅在分数大于零时询问撤回类型和次序。分数小于零时要求普通逐灯结果相符，不能含有撤回项。零分或自相矛盾时停止。最后从原话和登记表判断是否还有遗漏的设备，有疑问就撤下整份建议。分别测量拦住多少遗漏和错拦多少完整计划。

核验时把同一段双灯要求分成原话、只撤回第一项、只撤回第二项三句。逐句计分之外，还要统计三句都对的组数。另将两灯的四种初态分别送入临时模拟网关，逐项核对目标、保护项、其他灯和恢复结果。改变后恢复成功仍可能选错目标。查询、附带额外设备和定时等请求需另测任务本身是否完成，停止开关只证明这一分支没有建议写入。

### 在隔离的 9B 上从原话生成双灯计划

仅用于离线验收。调用方先独立核对冻结基座、分词器、模板、特征宽度和两份分类器的训练约定。分配一个空闲的专用模型实例，使用左侧填充，切换到评估模式。不要和在线服务共用实例，或让其他任务并发调用同一个输出层。

1. 用 `scripts/home_base_pair_kit.py` 的 `pack` 将 `SelectiveReviewer` 保存为私有 safetensors。它包含整句和逐灯分类器、撤回判断、撤回类型与次序的两组复核模型及漏项检查。保留每个模型自己的字符表和训练标识。另存整个文件的摘要和两份特征约定，不从待验证的文件里取信任依据。权重和词表只留在私有环境。
2. 用 `restore(raw, digest=…, contract=…, presence_contract=…)` 校验并重建。任一摘要或约定不匹配、缺层、多层、复核成员重复、数值不合法时停止。撤回模型按自身的词表重建，旧的数字识别复核依然要求完整的数字字符。
3. 调用 `scripts/home_base_pair_inference.py` 的 `preview(model, tokenizer, reviewer, room, text, contract=…, presence_contract=…, registered_rooms=…)`。一次前向计算并排处理整句和两个逐灯问题，每题都带原话。读取输出层输入，核对批次、原话和房间绑定，再生成建议。出错也撤销本次注册的钩子。独立的 `capture` 仅供私有训练或回放，不把向量传给研究接口或用户页面。
4. 重新从原话推理，逐一对比去掉计时字段的预览和原有记录。两者一致只证明结果可复现。再依据留出的完整目标统计答对、错做、遗漏、误改保留对象及未给方案的数量。模拟两灯的四种开关初态，核对每步读回和恢复。复核拦掉一条错答时，同时统计被拦掉的正确方案。

该接口始终返回建议，不能发送设备指令、创建预约或决定权限。分开记录模型用时、本地复核用时和整体用时。整体用时从调用预览到返回，另测浏览器、协议和实物响应。

### 统计本地能独立给出完整计划的比例

先固定导出记录、标准答案、两版模型包和回执的摘要。将每个题目的原始房间记录、标准答案 `Decision`、原版与候选版的完整离线回执传给 `scripts/home_base_plan_coverage.py` 的 `Sample`，用 `audit(samples)` 汇总。回执须来自带撤回标记的离线程序。工具会核对每条原始记录和评分请求的绑定，拒绝混用不同题目的回执或已经执行的结果。

- 比较 `reference.local` 和 `candidate.local` 中的 `exact / requests`。分母是标准答案要求本地操作、查询或盘点的请求。转交老师、停下、漏做一步或多改一项都不能记作本地完成。应当转交和应当停止的题另看 `mentor` 与 `stop`，不计入本地完成率。这里衡量本地 9B 和本地复核共同给出的计划，实物执行要另验。
- 同时看 `all.wrong_action` 与 `paired.new_or_changed_wrong_action`。前者统计错误的动作建议，后者包括原来错做一件事、后来换成错做另一件事的情况。`protection_only` 表示去向和动作都对，但保持记录不对。单看完整正确数会掩盖这些差别。
- 默认 `metric="intent"` 只把明确要求保持的设备列入标准答案的保持项。旧题只标注了所有受保护设备时用 `"plan"`，包括撤回的设备。只核对没有写入或没有开关电源时，标准答案传 `None`，指标用 `"no_write"` 或 `"no_power"`，仅计入 `constraints`。
- 相同房间目录、原话、其他已登记房间相同的题只算一次。采样时间变动不会增加题数。同题的评分要求、答案或两版结果有冲突时停止统计。并列动作顺序不影响得分，动作依赖和时序需要另外检验。
- `missing` 列出缺少正例的设备操作。一个包含多类操作的请求会出现在多个分类下，每类至多一次，必须整条计划正确才算通过。分类计数不能相加。测过一条通道、一个亮度值或一个窗帘位置，不能推出全部通道和取值都可用。

### 在同一份计划上核对用户的目的

离线实验分两步。先固定原 9B 和既有复核的回执，再让 `scripts/home_base_request_purpose.py` 读一遍原话。它只判断用户在处理文字、还有其他必须一并处理的要求，或没有发现这两种问题。它不能选择设备，也不能将“没有异议”当成操作许可。上游停下、转交、查询、盘点时原样保留。只有原本打算写入时，才可能撤下整份建议。此时 `steps` 和两类保持记录一同清空，`abstained` 保留原因。所有回执都是未执行的建议。

训练时用 `home_base_target_spans.encode(room, text)` 编码原话，把已登记对象换成设备类型，保留词序和设备出现的位置。把编码行和人工指定的三类标签组成 `samples`，另外提供评测行 `held`。调用 `fit(samples, held=held, seed=seed, steps=steps, size=size, seconds=seconds)` 前，外层训练进程须设置单线程、低优先级及资源上限。模型只从训练分区构建词表。检查重合时忽略空白、标点和设备名称差异。没有重合也不代表语义独立，需另留新房间和未见表达。

对照时固定一个模型或三份独立训练记录。三模型用 `scripts/home_base_purpose_panel.py` 的 `build(checkpoints)` 一次装载，每份 `Checkpoint` 由外部固定文件路径、文件摘要、训练设计摘要和词表。私有 safetensors 文件的元数据应为 `version=purpose.VERSION`、`design=训练设计摘要` 和 `vocab=sha(encoded(chars))`。运行前检验模型结构、数值和重复权重。下列调用不访问网关或模型服务。

```python
import home_base_purpose_panel as panel
from home_base_plan_coverage import Sample, audit

check = panel.build(checkpoints)
samples = []
for record, expected, advice in frozen_cases:
    reviewed, votes, elapsed_ms = check(record, advice)
    samples.append(Sample(record, expected, advice, reviewed))
summary = audit(samples)
```

只有三票中至少两票无异议才沿用原写入建议。三票各异也停下。单独统计改对、误拦、错误动作、本地完整率，以及同一段话放进不同上下文后整组是否全对。耗时包含本地核对原回执和复核，单独报告，不与 9B 推理、网页传输和设备读回混算。按实验固定组合，不据单条答案临时更换。

### 区分要求执行和讨论一句指令

同一段操作可以出现在执行请求、写作任务和教程问题中。用 `scripts/home_base_purpose_contrasts.py` 训练原有用途分类器，继续使用相同的三票复核接口。训练时标出两句中共同的操作，推理时只提供用户原话的原有本地编码。无需另一次 9B 评分。

1. 为同一房间、同一操作准备两个语境。用 `Contrast(room, operation, execute, language)` 分别标记要求执行和只处理文字的整句话。两句都必须完整包含操作一次，操作须指向已登记对象。核对两边所有设备提及的位置，拒绝额外目标、名称歧义或不匹配的片段。
2. 准备带原三类标签的回放集 `previous`、一组配对样本 `contrasts` 和留出编码行 `held`。按用途模块的规范化模式检查重合。另按房间、整组表达和设备顺序留题，同一请求换名或换顺序不算独立表达。
3. 外层训练进程设置低优先级、单线程 CPU、内存和时间上限。用 `panel.restore(checkpoint)` 还原冻结父模型。调用 `refine(parent, previous, contrasts, held=held, seed=seed, steps=steps, size=size, seconds=seconds)` 返回新模型和词表。批量须为 4 的倍数。一半回放旧题，一半按对采样。新增字符沿用未知字符的初始向量。保留全部监督标签，仅对父模型答对的旧题约束分布变化。对每对新题，要求文字任务相对执行请求更偏向语言处理。
4. 固定每份候选的配置、来源、词表和权重摘要，保存重载后再比较。把候选放回完整建议流程，统计撤下的错误建议、误拦、重新放行、整对同时正确的数量。另测旧分类器留出题。调过组合比例的题只作开发对照，必须再用未参与选择的题检查。任何单项提高都不能代替员工网页和实物验收。

### 两个点名对象到底要改几个

离线实验可以检查计划漏掉一个动作或多改了一个对象。仅当拟写入计划点名两个对象、动作都落在这两个对象内、原有检查未提出异议时，才比较要改变的对象数。复用三份范围评分，每票最高概率大于 0.9 才计入。两票都要求修改两个对象，而计划只改一个，或两票都要求只改一个，而计划改了两个，整份建议停止，原因记为 `count_conflict`。后一种情况下，即使两票对应该改哪一个意见不同，也足以反对两个都改。取消和不确定票均不算单个对象票。

仅在固定两组离线对照时打开该选项。以下 `options` 是已经校验并还原的 `home_base_contact_preview.build` 参数。两组使用同一份原始评分，每组各自复用已有的范围评分。

```python
import home_base_contact_preview as preview

def compare_scope(replay_score, options, record):
    def run(enabled):
        models = {**options["models"], "check_count": enabled}
        return preview.build(replay_score, **{**options, "models": models})(record)
    return run(False), run(True)
```

默认关闭。该检查不能补写遗漏动作，也不能识别所有未登记的目标。分别统计拦下的错误建议和误拦的正确建议。复现旧包须使用对应版本的源码，包含新复核代码的包需重新打包并校验，不能沿用旧摘要。此对照没有设备执行入口。

### 用同一个版本重放整条决策链

用 `home_base_request_kit.py` 固定一次完整的离线试验。它把 9B 的适配权重、21 份操作复核权重、13 份修订复核权重、3 份整句复核权重和数量检查选项关联到同一份清单。NF4 基座单独保管，清单通过内层摘要校验其分片、配置和分词器。复现还需要与清单匹配的源码。它只生成建议，不含预约、云端转交或设备执行入口。

在 Git 外创建空的私有目录。构建前从独立的训练记录核实各输入的摘要。下面的 `entries` 沿用修订复核包的 13 个槽位，`checkpoints` 是三份已固定的 `panel.Checkpoint` 组成的元组。

```python
import home_base_request_kit as kit

root.mkdir(mode=0o700)
planner = kit.edits.core.build(
    model, adapter, receipt, manifest, reviews, reviews_sha256, root / "planner"
)["digest"]
edits = kit.edits.pack(root / "edits", planner, entries)
pin = kit.seal(model, root, planner, edits, checkpoints, check_count=True)
report = kit.verify(model, root, pin)
```

将返回的 `pin` 存入独立的试验记录。`request.json` 最后写入，构建中断后要在新目录重新构建。复制到另一台机器后，先用原来记录的摘要校验，再用同一批原话和房间快照回放。参考答案留在评估端。

```sh
python scripts/home_base_request_kit.py verify --model "$NF4" --root "$KIT" --digest "$PIN"
python scripts/home_base_request_kit.py replay --model "$NF4" --root "$KIT" --digest "$PIN" \
  --input "$REQUESTS" --output "$NEW_RESULTS"
```

每行一个请求，含 `room`、`registered_rooms`、`snapshot` 和 `text`。每批最多 4096 行、16 MiB，每行最多 256 KiB。输入、输出都保留在私有目录，输出使用新文件。一批只加载一次 9B。先逐项比对两次运行的计划、保留对象、撤回对象和复核结果，耗时单列。再用参考答案核对计划是否正确。两次复现同一个错误也算复现一致，仍要计入决策错误。

### 分别学习哪些未登记设备仍在请求里

未登记的设备可能只是上下文。例如，用户先说要开风扇，又撤回了这件事，接着只要求开已登记的台灯。若用户说的是“我没有撤回”，只提议开台灯就遗漏了仍有效的要求。两种说法都提到了风扇，单看设备名无法区分。

`home_base_span_groups.refine` 是离线训练对照。输入含原标注回放集、成组对照和隔离的留出输入。每个样本按 `(row, marks)` 提供，`row` 由 `home_base_target_spans.encode` 生成，`marks` 以原文字符的左闭右开区间标出设备名。每个区间标成仍需办理的 `EXTRA` 或只属于上下文的 `CONTEXT`。

- 一台未登记设备有两种状态，两台设备有四种组合。同组的设备名及其顺序保持一致。按提及次序对齐每个字，容许改口措辞改变后文位置。训练比较一台设备时，另一台的状态保持不变。
- 每批一半回放旧标注，一半取完整对照组。训练检查对照是否齐全、标注是否越界或覆盖已登记对象，以及规范化请求是否与留出集重叠。训练数据的生成方还要保证语义匹配，登记设备同类型换名在编码后可能看不出来。
- 产物仍是原有的标注模型，推理接口和判定阈值不变。只替换离线候选的普通设备检查，双触点专用检查保持原样。不得用测试标签决定某一句采用哪份权重。

另一个对照采用同一批标注，先用 `home_base_span_continue.continue_fit` 逐条训练，再用已有的 `interpolate` 按字符对齐词表并混合两份模型的完整参数。每次实验先固定一个比例，整套请求共用同一份模型。下面的 `previous` 和 `families` 是使用前已核实与测试集隔离的训练数据，`config` 指定随机种子、步数、批大小和秒数上限。两种方法从同一份已校验的 `parent` 开始。

```python
from home_base_place_contrasts import interpolate
from home_base_span_continue import continue_fit
from home_base_span_groups import refine

grouped, _ = refine(parent, previous, families, held=held, **config)
rows = [entry for group in families for entry in group]
individual, _ = continue_fit(parent, previous, rows, **config)
blended = interpolate(parent, individual, fraction=0.8)
```

每次将选定的单份模型放入 `options["models"]["heads"]["omission"]`，用 `home_base_contact_kit.pack` 重新打包。数量检查开关在最外层清单固定。分别报告每组能否完整标出所有仍有效的设备名、正常请求被误拦的次数、错误操作建议数和整份计划是否正确。单独测到片段重叠不能算完整识别。回放时给各候选相同的 9B 评分，再用新房间与新说法核实泛化。当前实验未接入员工网页。

### 复查单路触点的开合方向与教程误操作

以下两项实验相互独立，均只用于离线开发。它们不更新办公室原有的模型或执行权限。

**设备名对照。** 对一条只提及一个面板或继电器一次的指令，用 `scripts/home_base_contact_alias.py` 构造同批四问。第一、二、四问保留原始范围、原始对象和整句用途。第三问从第二问复制，只在三个对象字段中把同一段登记名称换成类型代号。动作选项、通道、用户其余文字和选项顺序保持不变。已有重名或指代不唯一时不跑这项实验。别名不进入设备目录，不能用于查找实物。

```python
import home_base_contact_alias as probe
from home_base_score import score_batch

batch = probe.questions(room, text)
trace = score_batch(batch, score, turn_review=True)
original, alternate = probe.compare(room, text, trace)
```

`compare` 会根据原房间和原话重建问题，再核对投票、总批次摘要和选项分布。两份决定使用相同的范围与用途判断，分别选原名和代号那一问的答案。两份结果都指向原先登记的设备。对照只能说明该批输入对设备名的敏感性。不要把某个代号下的结果当成原三问的回执，也不要用它翻转已审核的指令。对成对的开合请求，要检查两条同时正确的比例，另列选错通道、选反方向、应停未停和原本正确却被拦下的数量。

另用 `home_base_contact_replication.questions(room, text)` 生成三问版，保留原范围和整句复核，第二问用类型代号代替唯一点名的面板或继电器。每批仍含三问，行动选项及顺序必须一致。把真实三问评分及同一套冻结复核器的构造函数传给 `replay`，独立比较抽取动作与整份计划的结果。

```python
import home_base_contact_replication as replication
import home_base_quantity_preview as preview

batch = replication.questions(room, record["text"])
trace = score_batch(batch, score, turn_review=True)
build = lambda reuse: preview.build(reuse, opts, revision, check)
diagnostic = replication.replay(record, trace, build)
```

这里的 `opts`、`revision` 和 `check` 与原对照使用同一组已验证的本地复核参数。复核器只能读取这一批已有的分数一次。结果分别绑定完整的原始请求和带代号的实际评分，供研究核查。不能将其发送到执行服务。三问版需要单独评分，不能把四问实验删除一列当成三问结果。

**独立复核。** 用 `scripts/home_base_effect_guard.py` 验证一次轻量判断能否同时识别写作、教程等非执行请求和单路触点的方向。把原句交给 `home_base_target_spans.encode(room, text)`，登记名称只保留设备类型。按意图给出 `withhold`、`close`、`open` 或 `other`。后者包括应执行的灯光、窗帘、背光及其他非单路任务。相同操作要配上询问步骤、改写句子和要求实际执行的不同语境。不能仅以引号或“现在”判断用途。

在有内存和时间上限的单线程低优先级进程中调用 `fit(samples, held=held, seed=seed, steps=steps, size=size, seconds=seconds)`，训练与留出行按忽略设备名和标点的模式隔离。词表、权重与训练设计摘要只留在私有目录。再用 `review(record, receipt, model)` 核对原始建议，包含按中文亮度扩展的回执。非写入请求保持不变。单设备单路操作需要方向一致，其他计划只接受整份否决或整份保留。新判断不能把反向操作改成正向、补发取消的请求、移除部分动作后继续，或授权执行。

统计时把误拦完整正确计划和拦下动作正确但保护项有误的计划分开。把错选方向改成停止只能算减少风险。只有完整回答符合预期才算改对。

### 单独验收批量评分和整份计划

**同一句话在不同批次中是否稳定？** 当设备和通道相同，一次建议闭合、另一次建议断开时，先固定基座、适配器、评分头、精度和设备目录。用 `home_base_contact_stability` 重放 15 种排列，逐次核对原始向量。每组包含三问、四问、原样重复、位置交换、同题重复、不同长度的相邻问题和单独评分。主请求与对照请求各需要唯一一次提及一台面板或继电器。

```python
import home_base_contact_stability as stability
from home_base_score import score_batch

args = room, text, companion_room, companion_text
traces = []
for name, rows, slot in stability.layouts(*args):
    trace = score_batch(rows, score, turn_review=len(rows) == 4)
    traces.append({"name": name, "trace": trace})
report = stability.measure(*args, traces)
```

报告区分原样重复的全部票是否一致、目标题的最高选项是否改变、向量是否改变、相同问题在同一批内是否选了不同答案。最大分数差按每个选项与三问基线的绝对差计算。实际的行数和补齐长度要在模型入口另行测量。仅凭输入文字长度、重跑一次或分数高低无法认定根因。混合批次只用于诊断，不能从中挑一个满意的输出用于执行。

**已有建议是否可以原样保留？** 用 `home_base_effect_pair` 在现有离线规划器之后增加两份独立训练的本地复核。使用原始登记名。沿用既有整句、范围、数值和改口检查。先固定两个训练设计、各自的词表与权重摘要。权重用 `safetensors.torch.save` 保存，元数据为 `version=home_base_effect_guard.VERSION`、`design=训练设计摘要`、`vocab=sha(encoded(chars))`。词表顺序要与各自的训练回执一致。

```python
from home_base_effect_pair import Checkpoint, wrap

checkpoints = (
    Checkpoint(path_a, digest_a, design_a, tuple(chars_a)),
    Checkpoint(path_b, digest_b, design_b, tuple(chars_b)),
)
reviewed = wrap(propose, checkpoints)
result = reviewed(record)
```

- `propose` 是已核验的本地离线规划器，每条请求只调用一次。也可用 `build(checkpoints)(record, receipt)` 回放已核验的完整建议。输入仍需由调用方核对版本和来源。
- 对唯一点名、没有附带保留项的单路开合，两个模型都要同意原方向。其余写入只在两份新增判断同时提出用途异议时整组停下。既有检查已经拒绝的请求保持拒绝。读取、转交和停止不会触发这两次推理。
- `result.receipt` 是原建议的副本或整组停止的建议，`findings` 记录两次判断，`elapsed_ms` 只计新增检查。`binding` 绑定版本、两组训练及权重摘要、原建议、异议和最终建议，供本地复核。它不能批准执行。
- 同一批分别统计旧方案和新方案的完整正确数、错误写入建议数及丢失的正确操作数。对于操作和讲解成对的请求，两条都符合预期才算整对通过。选反方向后停止仍未完成原任务。若本来就无需操作，正确停止才算答对。

以上两条路径相互独立。不将代号对照结果、批次排列或留出集答案用于选择实际计划。两项都没有硬件、预约及外部调用接口。

本轮训练配置、失败项及后续结果见[同一份验收记录](https://s.shareone.vip/s/home-training-tracker#decision-mentor-1227)。

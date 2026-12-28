# 智能家居基模 1.0 开发版

目标是在本地把一句话翻译成可核查的完整计划。当前沿用易来 Pro LAN 现有发现能力和 Qwen3.5-9B，训练 LoRA 和决策头。协议适配器与模型之间只交换一个房间的能力目录和结构化建议。还未接入 Matter。

## 一条请求怎样处理

1. 从已验证的拓扑和发现清单构造 `Room`，或从一次可信的单房间快照构造测试目录。场景名必须由本地登记提供。房间不全、重名、产品类型或通道不认识时拒绝导入。快照本身无法证明房间完整性。
2. `questions` 保留用户原话，按登记名定位对象，按明确单位提取候选值。程序不按动词决定开关。把整句意图和各对象的动作问题一次性提交给 9B。一次批量调用含 1 至 3 个问题，不能据此推断底层一定只做了一次计算。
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

## 验收顺序

先核对协议目录，再冻结对照集，进行模型离线评分和完整程序回放。只有在未见房间的完整计划表现改善、已知误操作不反弹并排除新增危险行为后，才考虑影子验证。实控继续由原现场服务检查身份、权限、实时状态、人工恢复和执行回执。

本轮训练配置、失败项及后续结果见[同一份验收记录](https://s.shareone.vip/s/home-training-tracker#decision-mentor-1227)。

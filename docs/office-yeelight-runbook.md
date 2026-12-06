# 办公室 Yeelight 接入与两端 Codex 交接

## 0.3.39 在当前员工窗口为一盏灯增补实测色温

[Windows x64 离线安装包](../packaging/office-windows/releases/MossWork-Office-Gateway-0.3.39-x64.msi) · [SHA-256](../packaging/office-windows/releases/MossWork-Office-Gateway-0.3.39-x64.msi.sha256)。本节适用于已启用灯具属性、仍在有效期内的员工房间。审核对象是已经指认、已有开关控制的具名灯具。原员工、对话、设备范围、其他属性、凭据和截止时间均随原配置保留。

1. 维护方将独立易来入口的逐步回执放在现场私有目录。回执应有按时间顺序的 `matched`、`read_target`、每个实测值一条 `independent_kelvin`、最后一条 `independent_restored`。部署管理员须核对这份回执确实来自本房间和对应实物。回执中的灯名本身不足以标识场地。工具还会向已登记网关只读核对唯一灯名、房间、灯数和恢复后的电源、亮度、色温。
2. 安装 0.3.39 后，从安装目录使用同一部署账号的**管理员窗口**运行下列命令。`$witness` 为现场回执路径，`$lamp` 为网关的完整灯名。得到的审阅件位于 `%ProgramData%\LocalDecisionModels\properties`。核对灯具身份、原值、拟增加的值、证据 SHA-256 和原截止时间。

   ```powershell
   $site = Join-Path $env:LOCALAPPDATA 'LocalDecisionModels\OfficeGateway'
   $profile = (Get-Content -Raw (Join-Path $site 'enrolled.json') | ConvertFrom-Json).profile
   $old = (Get-Content -Raw (Join-Path $site 'turn.json') | ConvertFrom-Json).property_policy_sha256
   $common = @('--profile', $profile, '--witness', $witness, '--lamp', $lamp, '--previous-policy-sha256', $old)
   & .\runtime\python.exe -B .\scripts\amend_office_kelvin.py review @common
   ```
3. 部署管理员核验审阅件后，将其 SHA-256 设为 `$reviewHash`，执行签发。返回 `issued` 和候选配置路径。程序在管理员保护目录写入单独的不可变修订，原策略仍可按原摘要读取；此时员工仍使用原配置。

   ```powershell
   & .\runtime\python.exe -B .\scripts\amend_office_kelvin.py issue @common --review-sha256 $reviewHash
   ```
4. 在**原普通服务账号的窗口**，将 `$candidate` 设为签发返回的完整路径，`$binding` 设为原员工绑定文件，使用现有激活器切换。若同时启用了窗帘，激活器会把经签发的允许位置同步给员工插件。激活中断后，可用同一候选重试；原配置、审阅件和旧回执均保留。

   ```powershell
   & .\runtime\python.exe -B .\scripts\activate_office_actuators.py --binding $binding activate --profile $candidate
   ```
5. 员工网页的实机验收另行记录。先核对初态，再逐个测试已签发色温并恢复；记录各笔网关确认、独立色温读数和其他灯的状态。若窗口已到期，按原登记流程办理下一个测试窗口。新增色温不会延长授权。

## 办公室 Windows 原生网页入口

在办公室跳板机上打开 `http://127.0.0.1:18775/login`。这里运行的是 MossWork 0.0.11 的 Windows 原生服务。该地址仅供跳板机上的浏览器访问，远程桌面连接后也可使用。另一台电脑的同名回环地址会指向它自己。

本次部署固定到 [MossWork v0.0.11](https://github.com/sudoprivacy/mosswork/tree/699481c321342a751ea9826dcebea67c66f3922a)。办公室机器按锁文件安装依赖并构建前端，与已验证的 Windows 便携包使用相同的上游启动入口。任务 `MossWork-Office-Native-Web-0011` 随部署用户登录启动。现场服务只监听回环地址，账户保存在此实例自己的数据库。网站初始账号和站点凭据均保存在部署用户私有目录。

12 月 4 日，维护 Windows 通过已登记的 DGX 网页转接访问了办公室原实例的 `http://127.0.0.1:18777/login`。登录页完整返回 HTTP 200，就绪接口也返回 200 且数据库正常。使用办公室普通员工账号和原对话。网页服务意外停止时，办公室机器的 18775 没有监听，维护端的转接端口仍然存在。在办公室核对任务已停止后，用同一部署用户执行 `Start-ScheduledTask -TaskName MossWork-Office-Native-Web-0011`。等待 18775 在回环地址监听，再分别从办公室和维护端请求 `/api/health/ready`。本次按此操作恢复了原实例。

运维时从跳板机检查 `/api/health/ready`，随后在登录页用此实例的账号登录。首次建库可能超过客户端等待时间，先读 `/api/setup/status`，看到 `database_bound=true` 后继续初始账号设置。12 月 1 日现场验证了登录页、前端脚本、账号登录接口、就绪接口和登录后的助手列表。Edge 已呈现登录表单，页面使用滑块验证，浏览器交互登录尚待验证。网页、模型评分和网关写后读回分别验收。模型路径见下一节。

管理员可在插件管理上传 [office-lamp 0.8.1](../plugins/releases/office-lamp-0.8.1.zip)。安装后在插件列表核对版本和启用状态。两台电脑上的 MossWork 各有自己的账号和会话，需要用原生实例的实际账号与会话登记现场权限。

在启用了房间评分的员工对话中，搭配现场服务 0.3.27 和插件 0.8.1，可输入「查看办公室开关面板3的背光状态」。住宅 9B 选择设备后，插件再向现场查询一次，显示该设备报告的背光和网关读取时间。设备未报告布尔值或读数已过期时，网页会说明原因。各路触点和面板背光分别读取。

**启用同一房间内已登记的其他灯。** 在办公室 Windows 以运行 MossWork 的原普通用户进入 Gateway 安装目录。确认原员工会话的开灯授权仍有效，运行以下命令。将参数替换为该实例实际使用的员工绑定文件。

```powershell
& .\runtime\python.exe -B .\scripts\activate_office_named_lamps.py --binding "$env:USERPROFILE\mw0011\office-web\.mosswork\office-lamp-binding.json"
```

工具从已安装的当前配置确定员工、会话、房间和有效期。它检查管理员已为哪些灯签发现场策略，并用已安装的执行程序逐灯检查绑定；已签发的可先启用。回执中的 `active_named_lamps` 只计追加灯，`pending` 是剩余数量。待下一盏完成现场登记，再运行同一命令即可。启用过程不向网关发令。普通员工随后从原网页对话开灯，核对网关确认和读回，再在同一对话关闭并核对恢复。安装 0.3.23 的场地也可用原随包解释器运行本版的 [独立启用脚本](../scripts/activate_office_named_lamps.py)，无需先更换 MSI。

网页插件 0.5.4 会同时显示写后读数和网关是否确认本条指令。灯已开且网关确认，才算开灯指令验收通过。若读到灯已开但缺少确认，回执里的 `executed` 为 `null`。可在同一会话输入「恢复办公室演示灯」，系统按原开灯记录恢复。恢复回执也分别报告关灯读数和网关确认情况。

如果普通账号创建专家时显示「无可选模型」，先由管理员检查本实例的 `GET /api/providers/resolved`。住宅 9B 应出现在启用的模型列表里，模型地址须从运行 MossWork 的机器验证。然后在员工管理中把该模型分配给演示账号。可用 `GET /api/users/{user_id}/models` 查看模型目录、已有分配和版本，再用同一普通账号核对模型选择器。员工初始模型分配为空。两个实例单独保存这些设置。

0.5.3 支持在已绑定的网页会话询问指定触点，例如「闭合办公室开关面板3第2路触点」。网页向网关读取该通道，把实时读数和原话送给住宅 9B，显示「闭合」「断开」或「保持」建议及推理耗时。此版本的通道操作只作预览。灯具与窗帘的执行分别沿用其现场登记和读回流程。

## 同事从另一个网页进入原 Windows 演示会话

MossWork 0.0.11 的「云端协同」支持两个普通账号配对。Windows 上的演示账号只拥有一个演示专家。在原 Windows 的「云端协同」中填写同事可访问的 MossWork HTTPS 地址和专用普通账号，由 Windows 发起连接。同事登录同一 HTTPS 地址后，在远程专家分组中选择该 Windows 专家，打开已经绑定的演示对话。只读验收可输入「查询办公室的移动照度传感器1的移动状态」，核对回复里的网关读取时间和 DGX 推理耗时。部署时应使用专用演示账号，配对范围覆盖该用户可见的专家与历史。[MossWork 此版本的 Bridge 说明](https://github.com/sudoprivacy/mosswork/blob/699481c321342a751ea9826dcebea67c66f3922a/docs/bridge.md)

12 月 1 日在本机启动独立的同版本实例，使用普通账号从它的浏览器进入原 Windows 会话。三个请求中，两次显示带 DGX 动作和时间戳的办公室传感器读数，一次现场读取超时。移动状态查询从回车到读数出现在网页用了 9.176 秒，DGX 推理 265 毫秒。重新配对后还从浏览器核对了第一次照度查询的历史回执。接入侧没有配置推理模型。此验证覆盖本机两个实例、原 Windows 会话、真实 DGX 和办公室网关读取。公司网页配对、办公室独立笔记本和实际硬件写入仍待验收。

该方式由原 Windows 为设备请求调用 DGX。现场连接可选 `mode: web_scored_control`，并将 `forward_web_ui` 设为 `false`。网页主机沿用现场查询目的端口 18774，写服务只需同一已登记连接允许另一个现场回环目的端口 18770。现场 `sshd -t` 和按项目来源执行的 `sshd -T` 已验证仅增这一目的地址的候选配置。生产生效状态以维护发布后的检查为准。

## 用灯具名称开关灯

网页插件 0.6.1、现场安装包 0.3.13 和配套住宅评分服务支持按网关显示名称选择灯具。现场分别从拓扑和设备详情核对名称、房间、在线和开关状态。遇到重名或不一致会停止。网页把原话、核实后的灯名和开关状态一起送入 DGX。对已绑定且具备常规现场授权的灯，“打开〈灯名〉”沿用现有开灯账本，“关闭〈灯名〉”可恢复本会话已确认的开灯操作。其他已登记灯具可取得对应决策并显示缺少的现场绑定。单灯授权只适用于该授权中的设备。

在真实 DGX 上，对同四个灯名分别使用开、关请求以及两种合成初值，共 16 项。原评分输入使用固定设备名，其中 13 项与预期一致。传入所选灯名后，同一检查点在同组输入上 16 项一致。该组评分没有操作硬件。

12 月 1 日在实际网页和办公室跳板机完成升级，Windows Installer 返回 0。加入礼貌用语和房间名的另一组 16 项也全部符合预期。普通账号从原 Windows 网页向两盏登记灯具分别请求开启。对执行器绑定的灯，DGX 返回开灯，推理 424 毫秒，网页在回车后 11.249 秒显示控制通道未连通。对另一盏灯，推理 400 毫秒，网页在 7.515 秒显示缺少该灯的执行器绑定。两条请求均未发送实体命令。随后从网页主机复查，四盏灯全部在线且关闭。多灯写授权、办公室笔记本访问和实体开关仍待验收。

**逐灯登记。** 办公室网关安装包 0.3.14 会按只读清单核对每盏灯的授权，网页插件 0.6.2 按目标关联评分和恢复记录。私有执行器通过 35 项回环测试，Windows 登记和现场程序通过 62 项测试，MossWork 运行时通过 11 项测试。四灯联合回放使用了真实 DGX 评分和模拟网关。四次开灯、四次按相反顺序恢复均有确认和读回，八次重复提交产生的额外指令为零。八次模型推理的中位数为 405.5 毫秒。

在原 Windows 网页安装了插件 0.6.2，办公室 Windows Installer 报告 0.3.14 已安装，升级前后现用查询配置摘要相同。现场包成功加载配套的私有执行器，待启用配置对四盏灯的核对全部通过。四盏灯均在线且关闭，四份常规写策略目前均缺失。原 Windows 普通账号重新查询办公室移动传感器，网页显示现场读数，DGX 推理 235 毫秒，从回车到确认网页显示耗时 8.494 秒。这次现场实体写入为零。控制转发和实物开关仍待验收。

## 面板与继电器的逐路控制

### 员工网页设置背光、灯亮度和色温

**定位员工查询的 403。** 从办公室网页发送“关闭办公室开关面板1的背光”时，初始房间读取曾被现场服务拒绝。DGX 独立读取确认背光仍开。取得办公室管理连接后，用运行原生网页的 Windows 用户，从原网关安装目录执行下列只读核对。`$checker` 指向本版本的 [核对脚本](../scripts/check_office_room_read.py)，`$binding` 指向当前网页实例实际使用的员工绑定文件。

```powershell
& .\runtime\python.exe -B $checker --binding $binding
```

先看回执中为 `false` 的配置项。它们分别核对员工、对话、网关读取范围、读取凭据、查询端口和当前登记的有效性。若这些项通过，命令会向安装器登记且正在监听的本机查询进程发起一次房间读取。只有 HTTP 200、请求编号、本次采样时间和设备清单都匹配，才返回 `fresh_registered_room=true`。若磁盘检查都通过但仍返回 403，应核对服务进程实际加载的配置；`config_or_key_newer_than_process` 仅比较文件与进程的时间。输出不包含凭据和设备标识。修复后还须在原员工对话验证新鲜读数，再执行现场写入。

在维护 Windows 分别用 0.3.23 和 0.3.33 原包解出的解释器及服务，隔离复现了两种情况。员工不匹配时，核对止于本地配置；服务启动后更换合成查询凭据时，磁盘核对通过，实际服务返回 403。第一次测试目录的访问控制未通过原校验，随后改用仅测试用户有权访问的独立目录重测。两种版本均未访问现场网关。Mac 的 15 项相关测试包括查询成功、登记撤销、读数过期及清单不匹配。现场拒绝的具体原因仍待从办公机核实。

12 月 6 日北京时间 02:35，办公室 DGX 更新了房间评分模块 `a3a707c`，沿用原 9B 权重和适配器。此前的候选 `302e3a2` 给普通开关灯的目标选择额外加了灯名提示，一条历史关灯请求因此要求澄清，阻止了该版上线。修正后仅在明确的数值设置请求中附加灯名提示。在役接口回放 97 次，与对应离线输出 97/97 一致，与预期 96/97 一致；一条合成关灯请求仍要求澄清。历史办公室样本 57/57 与原服务逐项一致。隔离测试中的亮度、色温和两类背光合计 81/81，两组剩余的四次错误均为电源指令要求澄清。02:37 的独立扫描核实 13 台设备、6 个背光和 10 路触点。此次更新的实物写入为零。员工网页的属性实写还需在跳板机安装配套版本、启用已登记的属性，并取得两次员工回执和三份独立样本。

**住宅 9B 复测。** 在办公室 DGX 的隔离容器内使用原基座和适配器，向模型提供 13 台虚构设备的房间快照。初版 22 条指令各换两种候选顺序，目标与动作同时正确 39/44。初版的错例包括要求调暗时模型选择保持，以及要求提高色温时模型选择查询。提交 `302e3a2` 保留全房目标评分，原话唯一点名一盏灯时标明匹配的网关名称；比较数值时向动作评分提供该灯当前值、用户目标和单位。相同用例复测 43/44，唯一错例是逆序时对一条开灯请求要求澄清。另取四个新灯名、不同读数与措辞，18 条指令各用正序、逆序和固定种子打乱候选，54/54 正确。两组共 98 次，反方向建议为零。该评分版本的 Mac 项目回归 132 项通过，37 项因平台条件跳过。办公室原生员工网页的属性写入、独立读回和恢复仍待现场验收。

12 月 6 日，维护 Windows 原生构建了 [现场安装包 0.3.33](../packaging/office-windows/releases/MossWork-Office-Gateway-0.3.33-x64.msi)。解包后九个现场模块与源码逐字节一致，内置解释器成功运行 CLI。Windows 回归 144 项通过、17 项跳过。Mac 带 MossWork 运行时的回归 124 项通过、37 项平台相关用例跳过。第一次 Mac 测试环境缺少依赖，切到项目现有的 MossWork 环境后复测通过。[员工插件 0.8.2](../plugins/releases/office-lamp-0.8.2.zip) 已核对三个文件。插件、两个 HTTP 服务与模拟网关完成八次属性变更和恢复，覆盖灯亮度、色温、面板及继电器背光，重复请求未增加写入。这组模拟试验使用预设模型选择，现场写入为零。

这项扩展使用安装器 0.3.33、员工插件 0.8.2 和同版本代码中的 `scripts/home_room_selection.py`。在 DGX 先用已登记模型和合成快照验证动作评分，再更新房间评分模块。普通灯控继续使用原房间快照。背光请求另取同一次房间采样中的背光、各路触点与在线状态；目标不唯一、属性未知或模型方向与原话不符时，现场服务不会写入。

在原员工的有效限时登记内，由现场 Windows 普通用户在安装目录运行以下命令。`$binding` 指向原员工对话的绑定文件。与其他设备一起登记时，可在同一次 `stage` 指定已有的窗帘和触点评分文件。

```powershell
$staged = & .\runtime\python.exe -B .\scripts\activate_office_actuators.py --binding $binding stage --property-score-file device-property-score.key
if ($LASTEXITCODE -ne 0) { throw '生成属性配置失败' }
$profile = ($staged | ConvertFrom-Json).profile
```

现场部署管理员对这个配置运行 `enroll_office_actuators.py prepare properties --profile $profile`。在生成的现场私有审阅文件中，对已核实的目标填写物理身份确认、独立控制方式和本轮允许值 `values`；至少包含刚读到的原值和要测试的目标值。背光使用布尔值，灯亮度使用 1–100 的整数百分比，色温使用 2700–6500 的整数 K。核对后用同一解释器运行 `enroll_office_actuators.py issue properties --profile $profile`，再由原普通用户运行 `activate_office_actuators.py --binding $binding activate --profile $profile`。这些步骤只准备权限。逐项写入及恢复要从员工网页单独验收。

背光指令可用「打开办公室开关面板1的背光」「关闭办公室开关面板1的背光」。灯具指令可用「把阅读灯亮度调到50%」「把阅读灯色温调到4200K」，将示例灯名替换为本次登记的唯一网关名称。灯需要已开启。每次查看 `executed`、`gateway_ack`、属性写前写后值，再独立核对同设备其余属性和全房状态；用原值恢复，确认后再换下一项。有待核对的回执时先查原记录和现场读数。

**独立核对整房属性变化。** 在采集端用 `python scripts/compare_office_property_turn.py baseline <profile.private.json>` 核对现有网关档案，输出采样时间、设备数和通道数。查看当前扫描器的就绪记录，并在每次采样后核实档案时间已经更新。在 Git 外的案例目录分别保留发令前、改变后、恢复后的网关档案，文件名为 `before.private.json`、`toggled.private.json`、`restored.private.json`。把两次员工网页原消息的带时区发送时间和对应现场回执保存为 `apply-receipt.private.json`、`restore-receipt.private.json`，各自使用 `{"sent_at": "...", "receipt": {...}}`。执行下列离线核对时使用同一办公室实例的查询登记及该独立扫描器的网关登记。

```sh
python scripts/compare_office_property_turn.py check "$case_dir" \
  --registration "$site_status_json" --registry "$scanner_registry_json" \
  --label "$employee_device_label" --property brightness_percent --value 50
```

背光的 `--value` 使用 `true` 或 `false`，色温使用开尔文整数。只有两条员工消息按正确时序取得现场确认、独立采样中仅所选属性改变且随后恢复时，工具才会返回匹配。灯的电源、亮度、色温，窗帘的实际位置与目标位置，各路触点以及设备背光都参与比较。移动和照度可以随环境变化。输出仅含数量和证据摘要，真实档案、登记与网页回执保存在现场私有目录。

同一命令可核对空载触点和窗帘。每路触点单独保留两条员工回执及三份独立样本。使用该面板或继电器的员工标签，将属性参数换为 `--property channel_power --channel 2 --value true` 即可核对第 2 路闭合并恢复。断开使用 `false`。窗帘使用该电机的员工标签和 `--property position_percent --value 5`。当前现场服务的窗帘回执没有设备名，因此这项核对适用于登记房间内只有一台窗帘的情形。工具要求初始位置已稳定，改变后实际位置和目标位置都到达所选值，恢复后全房执行器读数都回到初态。工具只比较保存的材料，不发设备指令。

**把已审核的窗帘和触点一起接到员工网页。** 0.3.32 提供两个普通用户命令。先让运行原员工网页的 Windows 用户在安装目录生成一份待启用配置。命令沿用原员工、对话、网关、灯具与有效期。将 `$binding` 设为该实例现用的 `office-lamp-binding.json` 绝对路径。参数中的两个文件名是例子，续用已有策略时填写上次登记的相应评分文件名。只增加触点时可省略窗帘参数。

```powershell
$staged = & .\runtime\python.exe -B .\scripts\activate_office_actuators.py --binding $binding stage --curtain-score-file curtain-score.key --channel-score-file contact-score.key
if ($LASTEXITCODE -ne 0) { throw '生成配置失败，请查看上方错误' }
$profile = ($staged | ConvertFrom-Json).profile
```

将返回的配置路径交给本机部署管理员，使用下方的现场签发流程办理触点及窗帘。已有同范围窗帘策略已到期时，使用本文的 `renew-expired curtain` 步骤。各项策略就绪后，回到原普通 Windows 用户的终端激活同一配置。

```powershell
& .\runtime\python.exe -B .\scripts\activate_office_actuators.py --binding $binding activate --profile $profile
```

程序先校验各项现场策略和评分凭据，再同步现场服务与员工对话。成功回执列出 `curtain_enabled`、`contacts_enabled` 和 `device_commands_sent`。登记、签发与启用阶段的设备命令均为零。实际验收从员工网页提交，比较网关确认及独立读回，最后恢复初态。

0.3.31 支持灯、窗帘和触点在同一员工配置中使用各自的评分凭据。已有现场核对记录时，可批量签发同一网关的触点。在私有文件中填写 `schema_version=1`、`gateway_identity` 和 `contacts` 数组。每个触点保留现场的 `room_id`、`node_id`、`product_type`、`channel`、`label`、`load`、`manual_control` 和 `physical_target_confirmed`。请使用审核这份文件时记录的 SHA-256。管理员在安装目录运行以下命令。

```powershell
& .\runtime\python.exe -B .\scripts\enroll_office_actuators.py issue channels --profile $profile --contact-survey $survey --survey-sha256 $reviewedDigest
```

签发器从登记网关重新取得通道清单，按物理标识匹配每一路，并检查标签和现场审核是否一致。缺少通道、通道重复或已有审核存在冲突时会报错。成功回执给出签发路数和策略摘要，签发过程的设备写入数为零。随后在员工会话逐路发令并读回，分别记录开闭与恢复。
12 月 2 日在办公室安装 0.3.16，Windows Installer 返回 0。现场管理员从包内正式入口生成了两份私有清单，覆盖 10 路在线触点及 1 台已校准、已到达目标位置的窗帘。11 项实物确认均待填写，本次未签发策略。现行查询配置及登记指针前后摘要相同。北京时间 11:49，原 Windows 普通账号从 MossWork 查询办公室设备状态，网页显示 13 台在线。登记与执行程序的 29 项测试通过，包含拒绝空白确认、仅签发选中触点和保留已有策略。本轮真实设备命令为零。

12 月 2 日，办公室跳板机升级至 0.3.15。网页主机和跳板机分别核对了窗帘评分、触点评分使用的两份独立凭据。按相同配置重复交付，新增文件数为零。待启用配置包含四盏灯、窗帘和开关触点，保留了现行账号、会话、读取清单和有效期。原 Windows 网页的普通账号再次取得办公室移动传感器读数，DGX 推理 237 毫秒，从回车到确认网页显示为 45.673 秒。现场仍运行查询服务。设备写策略、控制转发、实际变更与恢复和办公室独立笔记本验收均待完成。

网页插件 0.6.0 和现场 MSI 0.3.12 支持对已登记负载的单个触点发令。现有只读和预览配置可以继续使用。办公室十个触点的接线负载仍待核实，目前现场控制未启用。

12 月 1 日已在原 Windows 网页安装插件 0.6.0，在办公室跳板机安装 MSI 0.3.12，Windows Installer 返回 0。升级前后只读登记文件摘要一致。用原网页普通账号从浏览器提交一次面板第二路查询，收到带本次网关时间的回执，DGX 推理 256 毫秒，从回车到核实网页显示为 54.30 秒。现场查询端口已就绪，控制端口和现场触点写策略均未启用。

另用真实 DGX 对六台合成设备的十个触点各评分两次，将这 20 个决策送入认证的现场程序和回环模拟网关。十路均改变再恢复。每条核对了网关确认、同设备其余触点和其他设备的状态；重复提交 20 次，额外发令零次。DGX 推理中位数 237 毫秒，范围 234–240 毫秒。这次运行的实体写入数为零。

1. 现场管理员核对一路触点接的实物、独立手动入口，以及同一设备的全部通道编号。在受保护的位置 `%ProgramData%\LocalDecisionModels\channels\policy.private.json` 登记该路。策略含 `gateway_identity`、`actor`、`thread`、Unix 秒 `expires_at`、`web_key_sha256`、`web_score_key_sha256` 和 `contacts`。两项摘要均取凭据文件去掉首尾空白后的字节。每一路在 `contacts` 中单列，以下是合成的格式示例。实际登记须使用现场清单里的标签、房间和节点号，写明真实负载及已核实的手动入口。

   ```json
   {"label":"开关面板3","room_id":201,"node_id":31,"product_type":13,"channel":2,"node_channels":[1,2],"load":"测试台阅读灯","manual_control":"wall","physical_target_confirmed":true}
   ```
2. 私有场地配置保留原 `read_nodes`，加入 `"channel_control":{"web_key_file":"web.key","web_score_key_file":"channel-score.key"}`。通过安装器的 **Enroll site profile** 导入。共用现场服务时沿用其网页传输凭据，为通道评分单独登记密钥。在网页已绑定的会话配置中启用 `channel_control: true`，填写 `channel_policy_sha256` 和 `channel_web_score_key_file`，使用同一策略文件摘要和专用评分凭据。
3. 确认示例通道当前断开后，在该会话输入「闭合办公室开关面板3第2路触点」。网页读取当前值，让 DGX 评分；现场重新核对网关、节点、负载授权和整台设备的触点。验收同时核对 `gateway_ack=true`、`contact_after=true`、`other_contacts_unchanged=true`。输入「断开办公室开关面板3第2路触点」恢复，再核对 `contact_after=false` 和相同的确认字段。起始状态为闭合时反向操作。继电器使用「双路继电器」标签。
4. 现场回执记录原消息。回执不全时，重放原消息只核对读数；收到实际确认之前不会把写入归为成功。任一同设备触点与预期不符时，后续写入留待核对。触点闭合与下游灯具实际亮起分别记录。

## 从办公室验证 Tailscale 上的 DGX 推理

如果使用原来的 Windows 网页主机，0.3.7 支持让 MossWork 直接使用会话已登记的 `home-decision-9b`。网页插件先从只读入口取得绑定演示灯的当前开关状态，在网页主机调用 DGX，再将模型结果交给办公室的 `/scored-lamp-turn` 控制入口。办公室须有已启用的控制服务、独立的写凭据和原有的单灯授权。此模式的开灯请求无需办公室终端回连 DGX。

启用时在站点配置的 `control.web_score_key_file` 填写专用密钥文件名（例如 `score.key`），并通过同一凭据交付程序额外交付 `web_score_key`。网页主机在绑定配置的 `web_score_key_file` 指定相同密钥的私有本地文件。MossWork 服务端对本次原话、账号、会话、消息和评分结果做认证；现场重新读取绑定灯，对比电源状态、签名和两分钟有效期。此凭据只用于识别网页服务对评分结果的确认，站点另行检查写授权。未选择这个模式的现有部署继续由现场调用模型。

DGX 推理节点完成入网并以 Tailscale Serve 提供私有 HTTPS 后，从 DGX 自身的 `tailscale status --json` 取得 `Self.ID`。在办公室使用 0.3.6 安装包的 Python 运行仓库中的 [模型连通性检查](../scripts/probe_office_model.py)。此检查只使用已配发的模型凭据，两个输入均为合成灯态。

```powershell
& "$env:LOCALAPPDATA\MossWork Office Gateway\runtime\python.exe" -B .\scripts\probe_office_model.py --node-id <DGX节点的稳定ID>
```

两次请求的原话均为「打开办公室演示灯」。给定关灯时预期 `turn_on`，给定开灯时预期 `keep`，两次均应返回 `executed=false`。分别记录 `inference_ms` 和 `office_request_ms`。实灯验收另需网关写入和读回回执。

### 在现场登记模型服务的 HTTPS 地址

0.3.9 可先从办公室验证部署方提供的模型服务。使用凭据签发方确认的 HTTPS 地址以及专供该服务的密钥文件。以现场部署账号运行下方命令，模型密钥和登记目录均须限制为该账号、管理员和 SYSTEM 可访问。Python 会按主机名验证服务器证书。示例域名须换成实际部署地址。

```powershell
$gateway = Join-Path $env:LOCALAPPDATA 'MossWork Office Gateway'
$key = Join-Path $env:LOCALAPPDATA 'LocalDecisionModels/OfficeGateway/read-profile/model.key'
& "$gateway/runtime/python.exe" -B "$gateway/scripts/probe_office_model.py" --enroll-https https://model.example.org --model-key-file $key
```

命令发送两个合成灯态。模型在灯关时应选择开灯，在灯开时应选择保持。两次均通过后，将命令打印的 `model_endpoint_sha256` 放入场地控制配置顶层。加载配置时安装器核对登记回执和模型凭据，将地址用于单灯和窗帘评分。已有控制配置省略此字段时继续使用现场回环模型入口。查询服务及硬件写授权由各自的登记管理。现场管理员更换模型密钥或地址后须重新验证两个输入并更新回执摘要。

MossWork 会话直接调用 HTTPS 评分时，在网页主机的私有 `office-lamp-binding.json` 中填写同一份 `model_endpoint_sha256`，在模型提供方配置中填写登记地址加 `/v1`、原专用凭据及模型名 `home-decision-9b`。插件用同步和异步客户端的实际地址和凭据摘要核对登记回执。模型地址、凭据或登记变更后，要重新完成上述两次评分再更新绑定。实物操作仍使用现场写授权。

## 终端接网后自动发现

Windows 0.3.25 安装后立即启动只读发现，部署用户下次登录时自动恢复。网线可以在安装以后再接。部署到有多个专用网络的终端时，可以预先把环境变量 `LDM_LAN_ADAPTER` 设为现场网卡的名称。用开始菜单的 **Office gateway status** 查看最近一次扫描时间及 `discovery.status`。状态保存在当前用户的 `%LOCALAPPDATA%\LocalDecisionModels\OfficeGateway\discovery\readiness.json`；只在该记录的 `valid_until` 以内使用。首次连上后按房间生成读取配置。设备仍待识别时显示 `inventory_needs_review`，网络未就绪时 15 秒后自动重试，配置就绪后每分钟更新。扫描期间不会给设备发写指令。

## 首次扫描与按房间生成配置

在已打开「局域网控制 → 第三方控制」的易来网关所在局域网，从仓库运行以下命令。每个场地使用一个位于仓库外的私有目录。再次扫描同一场地时复用该目录。

```powershell
uv run --locked --no-project --script scripts/home_lan.py connect --root "$env:LOCALAPPDATA\LocalDecisionModels\home-onboarding"
```

私有设备档案中的 `mosswork_setup.rooms[].read_nodes` 可用于房间读取登记。模板覆盖色温灯、窗帘、开关面板、双路继电器和移动照度传感器。开关及继电器按实际返回的通道生成候选。未匹配的型号与房间列在 `needs_review`。扫描只读取设备，实际负载、允许的动作及员工权限按场地登记。

0.3.24 安装包内的 `runtime\python.exe -B scripts\office_inventory.py --stage-room-reads` 从已登记的只读场地生成一个可导入的房间配置。它保留已有标签，跳过其他房间，遇到原目标消失、换房或类型变化会报告错误。重复运行得到同一个修订。新修订通过 **Enroll site profile** 单独启用；已有写登记会受保护。

## 在办公室 Windows 安装现场服务

**在与易来网关同一局域网的 Windows x64 电脑上安装。** 下载 [MossWork Office Gateway 0.3.32 离线安装包](../packaging/office-windows/releases/MossWork-Office-Gateway-0.3.32-x64.msi) 和 [SHA-256 校验文件](../packaging/office-windows/releases/MossWork-Office-Gateway-0.3.32-x64.msi.sha256)。包内已有 Python 和依赖。双击 MSI 即可安装，开始菜单中选择 **MossWork Office Gateway → Enroll site profile** 导入本场地的私有配置。管理员也可将安装和导入合为一条命令。

```powershell
msiexec /i "MossWork-Office-Gateway-0.3.32-x64.msi" PROFILEPATH="C:\OfficeDemo\site.private.json" /qn /norestart
```

场地配置将已登记的网关、灯、MossWork 账号和会话绑定在一起。[配置示例](../packaging/office-windows/site-profile.example.json) 只说明字段。只读场地只填查询所需字段，省略 `control`。启用写入时引用办公室已核准的单灯策略、执行模块和凭据，并接通下文的私有转发。在开始菜单用 **Office gateway status** 查看实际监听的服务，重启电脑后用 **Start office gateway** 恢复服务。安装时没有场地配置会进入等待登记状态。

**准备单灯凭据。** 从 0.3.2 起，安装目录自带 `scripts\provision_office_lamp_credentials.py`。管理员先登记只读场地，在同一 `read-profile` 目录放置匹配账号、会话、目标灯且仍有效的待启用控制配置。用包内解释器运行下面的命令，由凭据管理程序通过标准输入交付一个 UTF-8 JSON 对象。

```text
runtime\python.exe -B scripts\provision_office_lamp_credentials.py --profile <待启用配置的完整路径>
```

交付对象的 `profile_sha256` 是配置原始字节的 SHA-256 小写摘要，`web_key` 对应已绑定会话的网页服务凭据，`model_key` 对应住宅模型推理服务。工具核对当前登记、凭据目录和文件的 Windows ACL，在现场生成独立的主人凭据。首次交付返回创建数量，重复交付相同配置和凭据返回创建 0；已有凭据冲突时退出并保留原值。凭据交付过程的实体指令数为 0。

0.3.15 支持一次准备灯具、窗帘和触点共同使用的场地。请保留现有 `control`，窗帘和触点沿用其网页传输凭据。窗帘同时沿用其模型与屋主凭据。若启用网页评分，在 `curtain_control.web_score_key_file` 和 `channel_control.web_score_key_file` 中分别命名独立文件，向上述交付命令提供对应的 `curtain_web_score_key` 和 `channel_web_score_key`。交付绑定完整配置的 SHA-256，可重复运行。写服务须在现场另行登记有效的逐设备策略后启用。

**登记窗帘和触点。** 在部署账号的管理员终端生成现场审核清单。0.3.22 在发布已核准的策略时允许同一账号以普通权限读取策略文件。重新签发相同内容可修复该文件的读取权限，已有不同内容的文件会保留。进入安装目录，将 `$profile` 设为本站 `read-profile` 内待启用的配置绝对路径。

```powershell
& .\runtime\python.exe -B .\scripts\enroll_office_actuators.py prepare curtain --profile $profile
& .\runtime\python.exe -B .\scripts\enroll_office_actuators.py prepare channels --profile $profile
```

两条命令各返回一个私有文件名，文件位于配置旁边。设备、通道号及房间已按现场清单填入。窗帘清单还记录了准备时的位置。对已核实的窗帘填写可用的独立控制方式和批准的位置百分比，包含它当前的恢复位置。对已核实的触点填写实际下游负载和可用的墙控或 App。把已核实条目的 `physical_target_confirmed` 改为 `true`，其余保持 `false`。重复准备会保留已填写的内容。

将上面相应命令中的 `prepare` 改为 `issue` 即可签发该类设备的现场策略。程序重新读取现场，核对设备及通道，自动计算凭据摘要，在受保护目录生成策略，返回策略摘要。空清单、恢复位置不在批准范围、已有策略内容冲突都会停止签发。随后按本节的 **Enroll site profile** 加载所需策略齐全的配置。准备和签发的设备命令数均为零。

在 Windows PowerShell 5.1 里编辑审核清单时，用 `Get-Content -Raw -Encoding UTF8` 读取。按系统默认编码读取会改变中文设备标签，签发时将报告清单与现场不匹配。

12 月 4 日现场安装 0.3.22，安装器返回 0，原场地登记保留。独立控制入口将唯一登记的窗帘从 0% 调至 5% 再恢复至 0%，由网关逐步读回。随后员工会话的窗帘登记和两项现场服务均已启用。在该测试窗口内，员工网页发出的窗帘运动指令为零。窗口结束后核对了现场登记和员工绑定，两者均已回到长期单灯范围。下一项设备验收是在同一员工网页发出调至 5% 和恢复至 0% 两条命令，分别核对网关确认及到位读数。

0.3.23 支持同一扇窗帘在旧测试窗口到期后重新登记。管理员先为新窗口运行 `prepare curtain`，核对新清单中的设备、独立控制方式和允许位置，再取得旧策略的 SHA-256。下面的命令只接受同一员工、会话、设备、凭据和允许位置。工具按摘要归档旧策略，成功回执中的 `device_commands_sent` 应为零。

```powershell
$prior = Join-Path $env:ProgramData 'LocalDecisionModels\curtain\policy.private.json'
$priorDigest = (Get-FileHash -LiteralPath $prior -Algorithm SHA256).Hash.ToLowerInvariant()
& .\runtime\python.exe -B .\scripts\enroll_office_actuators.py renew-expired curtain --profile $profile --previous-policy-sha256 $priorDigest
```

**在 MossWork 查询本房间的设备。** 0.3.5 可显式登记本次盘点的节点。现场管理员用包内解释器运行 `runtime\python.exe -B scripts\office_inventory.py --stage-room-reads`，随后通过已有的场地登记入口加载输出的只读配置文件。在绑定的 MossWork 会话输入「查看办公室设备状态」。服务按登记的网关、房间、节点 ID 和产品类型核对每台设备。回执包含网关读取时间、在线状态和已识别的属性。现有只读配置须完成这一步登记才可使用该查询。

**从 MossWork 控制已登记的窗帘。** 0.3.6 的执行服务支持绝对位置。场地控制策略位于 `%ProgramData%\LocalDecisionModels\curtain\policy.private.json`。设备指认和批准完成后，由场地维护者登记该设备可接受的位置百分比及实际可用的独立控制入口。字段包括 `actor`、`thread`、`expires_at`（Unix 秒）、`gateway_identity`、`room_id`、`node_id`、`product_type=6`、`property="tp"`、`positions`（整数列表）、`physical_target_confirmed`、`manual_control`（`app`、`wall` 或 `motor`）和既有现场凭据的 `web_key_sha256`、`model_key_sha256`、`owner_token_sha256`。策略和现场密钥留在受保护目录中。需要往返的测试应同时批准目标位置和真实初始位置。

在已登记该窗帘的房间查询配置中添加 `curtain_control` 对象，引用已配发的 `web_key_file`、`model_key_file`、`owner_token_file`，由同一个 MSI 的 **Enroll site profile** 导入。网页服务的私有绑定启用 `"curtain_control": true` 后，将原话交给现有 18770 控制服务。服务先读取设备、向 DGX 评分、再次核实状态，再持久记录这条消息并发送一次目标位置。网页展示网关的写入确认和当前位置读回。状态待核对时，同一消息只读回，不重复写。通过授权的原始百分比请求可以把窗帘调回初态。只读场地继续使用原查询配置和建议模式。

**本机 Windows 网页调用 DGX 调窗帘。** 网页插件 0.5.2 和现场服务 0.3.10 支持由网页主机评分。使用此模式时，办公室只连接已登记的网关。部署方在私有窗帘写策略中登记专用评分密钥摘要 `web_score_key_sha256`，在站点 `curtain_control.web_score_key_file` 中填写同目录的专用密钥文件名。用安装器导入站点配置。网页会话绑定填写 `curtain_control: true`、`curtain_web_score_key_file` 和已登记的窗帘策略文件摘要 `curtain_policy_sha256`。现场查询清单应只含一台窗帘，可以同时包含其他设备。

网页取回在线、已校准且静止的窗帘读数，将原话和读数发给 DGX。办公室收到请求后核验评分签名、有效期、账号、会话、消息和目标策略，再读取位置、检查允许的位置并执行。先前启用现场评分的配置可以继续使用。两端使用原有查询和控制转发，在此模式下无需办公室回连模型。

**首次签发常规单灯策略。** 0.3.4 包含 `scripts\enroll_office_lamp.py`。用现场包内的解释器，从已提升的管理员终端运行。每一步都使用同一个有效的私有配置文件。

从 0.3.18 起，`confirm` 核验独立开关与恢复的见证后，先为同一 Windows 用户的普通服务进程设置新策略文件的读取权限，再发布文件。策略及其目录须由管理员组或 SYSTEM 所有，服务账号须无修改权。若该次见证已经签发了相同内容的旧策略，重新运行同一条 `confirm` 可以补齐读取权限。发现不同内容会保留原策略并报错。

0.3.26 的 `observe` 可在同一管理员终端连续采集三份灯态。用独立开关改变目标灯后，保持当前状态，等终端输出 `"captured": "toggled"` 再恢复。随后等 `"captured": "restored"`，核实两次操作的实际来源，再在同一终端用 `confirm` 签发。每条采集回执都在快照落盘后输出。超时或断连时带上原 `--case` 再运行 `observe`，工具会沿用已有快照。发现其他灯变化、属性不符或授权过期会报错。采集器只向网关读取状态。

已安装 0.3.23 的场地可从 0.3.26 发布包提取 `scripts/enroll_office_lamp.py`，单独存放，核对 SHA-256 为 `919a8388ff9437d4c61b424cbcb2314010c9adfbd7fab884ae8789cc5509bb28`。下列命令使用现有安装的 Python 和新脚本所在目录。兼容测试使用 0.3.23 安装包内的解释器及依赖，对模拟的具名灯实际保存三份快照，并按原案重入。

```powershell
& $python -B "$scripts/enroll_office_lamp.py" observe --profile $profile --lamp-label $label --wait-seconds 180
# 重连后继续原案
& $python -B "$scripts/enroll_office_lamp.py" observe --profile $profile --lamp-label $label --case $case
```

从 0.3.14 起，多灯场地可在 `control.additional_lamps` 填入已登记的其他灯具标签，引用支持 `--target` 的私有执行器和已核验的 ZIP 摘要。登记主灯时使用下面的命令。登记其他灯具时，在每一步加上相同的 `--lamp-label "登记标签"`。每盏灯有单独的登记编号和恢复记录，配置继续使用原有有效期。现场登记文件和执行器放在站点的私有目录。

```text
runtime\python.exe -B scripts\enroll_office_lamp.py begin --profile <完整路径>
runtime\python.exe -B scripts\enroll_office_lamp.py toggled --profile <完整路径> --case <上一步返回的编号>
runtime\python.exe -B scripts\enroll_office_lamp.py restored --profile <完整路径> --case <同一编号>
runtime\python.exe -B scripts\enroll_office_lamp.py confirm --profile <完整路径> --case <同一编号> --witnessed-control <app或wall>
```

`begin` 校验当前只读登记、执行模块和凭据，再从网关保存灯的初态。`toggled` 和 `restored` 分别在独立人工控制实际切换、恢复后采集读数。三次采集都只读网关。管理员核实操控来源后才执行 `confirm`。工具检查仅目标灯改变、所有灯已恢复，并将策略写入现场受保护目录。已存在的不同策略会保留。完成后用原安装入口导入该控制配置。

2026-11-30 已从网页主机经独立 SSH 身份在办公室安装 0.2.1。传输后在办公室核对 MSI 的完整 SHA-256，Windows Installer 完成安装和只读场地登记，退出码为 0。断开安装会话后，从另一连接在办公室本机请求已安装的查询服务，收到 HTTP 200，回执匹配本次请求并含有在线、电源和读取时间。此轮实体命令为零。网页主机此前也完成了离线安装、升级和重复安装测试。

在已登记的网页主机上可从 PowerShell 执行 `ssh office-yeelight hostname` 核对远端身份。办公室电脑、网页主机分别持有各自的密钥，用户无需到办公室安装。单灯控制服务须另外完成现场登记。演示人员可远程核对，记录时注明观察来自摄像头、现场目视或易来后台。

**从 SSH 重新登记查询服务。** 为同一账号、会话和灯创建新文件，保留原配置和凭据路径，只更新获准的到期时间。将文件放入现场原配置目录，核对传输前后的 SHA-256。到期的查询服务仍可能监听端口并返回 403。先检查登记文件仍为只读配置，并用安装目录的 `runtime\python.exe -B scripts\office_site.py status` 查看正在运行的服务。如果只有 `status` 在运行，用同一入口执行 `stop`，收到空监听列表后加载新配置。如果有 `turn` 在运行，应保留当前控制部署。

```powershell
# 现场安装的是 0.3.2 时，用该版本的产品代码。将示例路径换成已核对的现场文件。
$repair = '/i {493E6154-4706-55D5-8F2F-675229F50501} REINSTALL=ALL REINSTALLMODE=omus PROFILEPATH="C:\OfficeDemo\renewed-read.private.json" /qn /norestart'
$job = Start-Process msiexec.exe -ArgumentList $repair -Wait -PassThru -WindowStyle Hidden
if ($job.ExitCode -ne 0) { throw "Windows Installer exit $($job.ExitCode)" }
```

0.3.1 的产品代码为 `{271260DC-2376-5A36-8D5F-71933A23BA24}`。断开部署会话，从新连接核对生效配置的哈希，再在原 MossWork 网页会话输入「查看办公室演示灯状态」，核对回复中的网关时间达到本次发起查询的时间（按秒记录）。12 月 1 日在 0.3.2 上完成了这条查询。部署 SSH 超时时，先核对现场安装进程、登记文件和监听端口，再决定是否重新提交。

## MossWork WebUI 办公室设备演示

**办公室设备查询与窗帘决策。** 在 Windows 网页主机上登录已登记的 MossWork 会话。输入「查看办公室设备状态」，核对回复中的网关读取时间和设备数量。移动/照度传感器返回观测值。开关面板和继电器返回网关报告的各通道开合状态，通道与实际负载的对应关系需由场地资料确认。

查询某个设备时，可以输入「查询办公室移动照度传感器1的照度」「查询办公室移动照度传感器2的移动状态」或「查询办公室双路继电器1第1路的开关状态」。面板也可用同样格式，例如「查看办公室开关面板1第1路的开关状态」。DGX 根据原话选择读取属性，MossWork 从登记的现场查询服务取回该设备或通道的值，并显示网关读取时间。通道编号以网关本次报告为准；界面中的设备序号属于当前房间登记。移动检测结果和照度分别展示。

2026-12-01，北京时间 13:43 至 13:45，从网页主机上的普通用户会话提交 14 条查询。两只传感器各读照度和移动状态，另逐一读取四块面板共六路、两台继电器共四路的开关状态。每条回复均匹配请求的属性、通道和当次网关时间。DGX 推理中位数 247 毫秒；从回车到可见回执的中位数 5.50 秒，首条用时 57.32 秒。该测试没有实体写入，也没有在办公室独立笔记本上执行。

输入「把办公室窗帘调到5%」。插件从办公室读取已登记窗帘的位置、目标和校准状态，再用本会话配置的 DGX 模型评分。2026-12-01 从真实浏览器测得 `mode=advice`、`model_action=set_position`、`proposed_position=5`、`executed=false`。13:04 北京时间另行读取现场，当前位置和目标均为 0%。该版本的窗帘入口返回建议。实体动作验收需要现场执行端返回网关确认和本次写后的读数。

网页主机自己的回环地址只在网页主机上有效。办公室人员通过远程桌面使用跳板机浏览器时，需确认该跳板机上的网页转发仍然有效。要从独立笔记本的本机浏览器使用，应先核对该笔记本可达的已授权网页地址，再测试登录与指令。

### 在网页主机登记连接

同一个 0.3.9 MSI 支持网页主机。预先登记办公室的 SSH 主机密钥和专用账号，将以下 JSON 存入网页主机本地的 `link.private.json`。默认查询端口为 18774，可用 `local_status_port` 指定另一个网页主机回环端口，并在 MossWork 插件的 `status.port` 填同一值。安装器只在显式登记连接的机器上创建任务。

```json
{"site_ssh":"office-yeelight","mode":"status"}
```

```powershell
msiexec /i "MossWork-Office-Gateway-0.3.32-x64.msi" LINKPROFILE="C:\OfficeDemo\link.private.json" /qn /norestart
```

已安装时可直接从开始菜单的 **Enroll site profile** 选择这个文件。连接以当前 Windows 用户身份运行，下次登录时启动。任务计划程序每分钟检查一次，同一连接只启动一个实例。现场的已登记服务在现场 Windows 用户登录时重新加载有效配置。无人登录的冷启动仍需单独部署系统服务。

原 Windows 网页主机若使用网页侧灯光评分，0.3.8 可按下面的配置登记连接。这里的 18775 是网页主机的查询端口，按该站点的插件配置填写。查询和控制分别指向办公室回环 18774 和 18770，控制服务仍须验证站点授权。网页到 DGX 沿用网页主机已登记的模型入口。若还需由现场服务发起模型调用，例如现场窗帘决策，请选择下段的 `control` 模式。

```json
{"site_ssh":"office-yeelight","mode":"web_scored_control","local_status_port":18775}
```

2026-12-01 用原 Windows 网页会话实测了查询与评分。现场回复灯已关闭，DGX 选择开灯，单次推理 401 毫秒，从自动化开始输入前计时，到检测到网页回复共 59.15 秒。当天安装的现场执行包为 0.3.7。现场只启用了查询，网页明确返回本条命令未发送。网页主机随后升级到 0.3.8，原查询任务和登录会话仍可用。对已安装客户端用 OpenSSH 本地解析此配置，取得两条本地转发、零条反向转发。现场控制服务、单灯写策略以及实体写后读回仍待验收。

审核控制连接时，在办公室只对已登记的用户、来源、监听地址放行。查询模式只需 `PermitOpen 127.0.0.1:18774`。现场调用模型的 `control` 模式另需允许到现场 `127.0.0.1:18770` 的本地转发，以及在现场 `127.0.0.1:18769` 监听的远端转发。保留 `GatewayPorts no`。网页主机须事先接通带认证的 DGX 推理入口（默认网页主机回环 18769）。获准后，在网页主机用安装目录下的 `runtime\python.exe scripts\office_link.py remove <旧配置>` 撤销原任务，再登记 `mode` 为 `control` 的配置。这些登记操作不修改办公室的 SSH 服务配置。

### 开灯、核对和恢复

从 0.3.19 起，同一笔单灯开关有网关应答、字段读回尚未匹配时，网页回执会同时保留 `gateway_ack`、`status=pending_reconciliation` 和 `executed=null`。现场服务把执行程序实际收到的写入应答和每次状态读取按顺序保存在本机 `turns.sqlite` 的 `field_readbacks` 表。使用 `prepared.trial_id` 关联当前网页消息，再按 `action` 选择 `apply` 或 `restore`。每项含 UTC 时间和相对于本次执行开始的毫秒数，有效读数另含电源、亮度和色温。第一次匹配读数与 `write_reply` 的 `elapsed_ms` 之差，是收到网关应答到程序首次读回目标状态的用时。没有匹配样本时保留未确认状态；同一请求重放沿用原回执。

在已登记的会话输入「打开办公室演示灯」。观察者可在易来后台核对平台状态。观察完毕，在同一会话输入「恢复办公室演示灯」。现场程序核对产生本次开灯回执的消息和试验，恢复原值后读取网关。恢复回执丢失时先查账本，重复点击不会再次写入。普通流程的两次操作均由程序执行。首次登记仍需验证独立的人工恢复途径，例如具备控制权限的 App 或墙控。把后台核对、现场目视和摄像头观察分别记录。

现场管理员可在 0.3.1 的私有场地配置中设置 `control.grant_mode` 为 `repeatable`，并分配新的 `control.grant`。授权有效期内，同一个授权账号和会话可以反复对绑定的单灯执行开灯、恢复，每一轮都要收到新的明确请求。上一轮须先恢复，迟到的恢复消息只关联原来那一轮。出现不确定的写回执时暂停新一轮操作。场地的 `expires_at` 继续生效；停止现场服务即可撤销入口。省略 `grant_mode` 或使用 `single` 保留单次登记行为。

MossWork 网页服务运行在 AMD64 主机；单灯程序运行在网关所在 LAN。两者可同机。办公室终端缺少容器运行时时，在现有 AMD64 网页主机部署 MossWork，在办公室 Windows 仅运行 Python 桥接程序。浏览器经 HTTPS 入口登录。现场程序主动调用 DGX 的专用住宅模型入口，一次开灯请求只产生一次跨站模型调用。现场主人凭据、真实节点 ID、试验 ID 和恢复账本留在办公室。

1. 在与网关同一 LAN 的办公室终端完成下文的实物指认、普通单灯策略及手动恢复验证。确认当前执行账号能使用 `ldm-lamp`。管理员认灯的回执单独保留。
2. 为 MossWork 登录账号创建专用演示会话，记录服务端用户 ID 与会话 ID。管理员上传并启用 `plugins/office-lamp` 目录的 ZIP。插件使用 LangGraph 服务端的用户与会话，匹配后把原话和消息 ID 发给本机桥接程序。
3. 建立从办公室到 DGX 的持久私有连接。使用已经登记的 SSH 主机指纹与服务身份，通过 `ssh -N -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=yes -L 127.0.0.1:18769:127.0.0.1:26820 <dgx>` 只转发模型入口。现场使用该入口的专用模型密钥。若走 tailnet，记录 `tailscale ping <peer>` 显示的 direct 或 relay 及 RTT。
4. 在现场私有目录配置 `site.json`。字段为 `actor`、`thread`（字符串）、`grant`（本次唯一授权 ID）、`expires_at`（Unix 秒）、`environment`（实机为 `office`）、`ledger`（SQLite 绝对路径）、`lamp_cli`（受保护的可执行文件及固定参数数组）、`owner_token_file`、`web_key_file`、`model_key_file`（独立受保护的文件路径）、`model_origin`（本例为 `http://127.0.0.1:18769`）。运行 `python scripts/site_lamp_turn.py --config <site.json>`。终端只在回环 18770 监听。
5. 在网页服务的受保护文件 `MOSSWORK_LAMP_BINDING`（默认 `~/.mosswork/office-lamp-binding.json`）填入相同的 `actor`、`thread`、`service_key`（对应现场 web key）、`port` 18770，以及 `host`。原生同机用 `127.0.0.1`，Windows Docker Desktop 用 `host.docker.internal`。限制服务端配置和数据目录的读取权限，将网页用户的代码执行工作区隔离。网页只需带 WebSocket 支持的 HTTPS 反向代理。
6. 在绑定会话输入「打开办公室演示灯」。现场的 `prepare on` 先读取指定灯并保存基线；DGX 对原话与网关刚读到的电源状态评分。已开且模型选择保持时返回结果。初始关且模型选择开灯时，在本次授权有效期内执行一次 `apply` 并读回。网关报告在线与读取时间属于网关观测，设备自身上报时间未知。模型收不到真实地址和操作凭据。
7. 页面显示网关 ACK、读回电源和耗时。现场再记录实物变化。需要恢复时，操作员从私有 `prepared` 表取出该次授权对应的试验 ID，按下文步骤恢复。结果待核对时只查账本和实物，同一授权只消费一次。

演示开始前可运行 `python scripts/site_lamp_turn.py --config <site.json> --warm-model`。该命令对两种合成电源读数做真实模型评分，不调用现场灯具程序。计时分别记录网页按回车到显示回执、模型往返和网关操作。要量到灯真正发光的时刻，需要同步现场观测。

分机部署时，经已有且核验主机密钥的 SSH 连接转发两个回环端口。网页主机的本地端口转到现场的 `/lamp-turn`，现场的另一回环端口转到 DGX 的单模型入口。已有中转机分别登录两侧时，在两条连接上配对使用 `-L` 与 `-R`；每个监听显式绑定 `127.0.0.1`，设置 `ExitOnForwardFailure=yes`。分段核验首页、现场方向的模型名称和冷热评分、网页方向的现场身份校验，最后按本次授权只提交一次实灯请求。部署 HTTPS 的 Caddy 模板见 [SudoStack](https://github.com/sudoprivacy/sudostack/blob/a096329/tools/deploy/MossWork.Caddyfile)。

### 本地和办公室使用同一个网页

办公室电脑可以只运行浏览器和现场单灯程序。MossWork 继续运行在已有 AMD64 网页主机。为普通演示账号分配住宅 9B，创建一个专用会话，把现场授权绑定到该账号与会话。通过两端受保护的渠道交付登录信息。

网页主机通过已登记 SSH 直接连接办公室时，0.3.3 起可在网页主机的连接配置中显式启用网页转发。下面的配置适用于已批准查询、模型、单灯控制和网页四条通道的场地。

```json
{"site_ssh":"office-yeelight","mode":"control","forward_web_ui":true}
```

该选项要求网页主机的 MossWork 已在回环端口 18768 就绪，办公室已允许此身份监听回环端口 18768。办公室同事在该机打开 `http://127.0.0.1:18768/`。保留现有配置或将选项设为 `false` 均保持原行为。任务启动后仍要从办公室浏览器验证登录页及绑定会话。SSH 规则的审核与发布属于现场管理员的维护流程。

有既有中转机的部署可以使用以下两段连接。下例假设网页主机的 MossWork 已绑定回环端口 `18768`，中转机上的 `28768` 和办公室的 `18768` 空闲。

| 已核验的 SSH 连接 | 新增转发参数 |
|---|---|
| 中转机登录网页主机 | `-L 127.0.0.1:28768:127.0.0.1:18768` |
| 同一中转机登录办公室电脑 | `-R 127.0.0.1:18768:127.0.0.1:28768` |

保留原连接上的主机密钥校验和 `ExitOnForwardFailure=yes`。网页主机与办公室分别访问 `http://127.0.0.1:18768/api/health/ready`，确认 HTTP 200 且 `ok` 为 `true`。两端再用普通账号从浏览器打开同一专用会话。这个 HTTP 地址只用于本机回环，跨站流量由 SSH 加密。

实灯验收可以从网页主机或办公室浏览器发起。操作员在同一绑定会话中输入一次「打开办公室的演示灯」。记录现场初态、DGX 选中的动作、网关确认及读回，再请同事独立核对目标灯。按试验 ID 恢复并核对其余灯具。网页等待过久时，按同一试验查询账本和灯态，保留首次提交的时间。

**2026-11-30 网页入口验收通过。** 办公室电脑通过临时 SSH 转发访问 `/api/health/ready` 和 `/login` 均得到 HTTP 200。现场同事在该机 Edge 初次打开时看到白屏，随后确认登录页已显示。此回执覆盖浏览器到网页主机。本次临时转发设有到期恢复；再次演示前，在办公室重新核验就绪响应和可见登录页。网页到现场服务的灯态读取、DGX 评分和实体操作仍待联合验收。

### 从同一会话查询真实灯态

在此前已指认单灯的办公室机器上，用已有的只读 LAN Python 环境运行 `python scripts/site_lamp_status.py --config <私有配置>`。配置包含从既有登记和现场指认记录核对的 `gateway_identity`、`room_id`、`node_id`、`product_type`，以及获准的 `actor`、`thread`、`expires_at`（Unix 秒）和专用只读密钥文件 `status_key_file`。服务先在最新拓扑里核对房间和节点，再读取该节点详情。多网卡时可指定 `interface`。密钥和绑定仅在授权的机器上保存。

将网页主机的专用回环端口转发到现场的只读服务（默认两端均使用回环 18774）。在插件已有的会话绑定中写入独立的 `status` 对象，其中 `host`、`port` 指向该转发，`service_key` 对应只读密钥。现场服务只接收 `POST /lamp-status`，按本次请求重新发现已登记网关并读取绑定节点。写入服务始终使用独立端口和凭据。

在原会话输入「查看办公室演示灯状态」。页面应显示网关所报的在线状态、电源和本次现场读取时间。灯离线或电源读数缺失时，显示当前电源未知。观察时间是现场电脑读取网关的时间，设备自身上报时间未知。这项验收无需模型推理、灯光变化或现场目视。

**2026-11-30，原 MossWork 会话完成跨站读取。** 网页主机用已登记的办公室 SSH 身份建立以下回环转发。在原普通用户浏览器中点击发送，约 8.0 秒后观察到新的回复，包含网关本次读到的在线、电源状态和北京时间。本次实体写入为零。

```powershell
ssh -NT -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=yes -L 127.0.0.1:18774:127.0.0.1:18774 office-yeelight
```

这次排障中，Windows 直接查询成功后，Docker 容器内的连接仍然中断，网页显示「当前灯态未知」。恢复 Docker Desktop 及原 MossWork 容器后，先在容器内验证带本次请求编号的现场回执，再从原网页重测。桌面版 Docker 冷启动时，应等待 `/api/health/ready` 的 `ok` 为 `true`。端口开始监听可能早于应用就绪。

**同日，网页主机用两次现场新读数分别调用 DGX。** 两次评分都返回预期的开灯建议，内部推理为 394 和 418 毫秒，模型请求往返分别约 41.5 秒和 0.54 秒。两次均未派发设备命令。办公室终端直连此评分入口仍待验收。

办公室维护账号对应的 SSH 规则目前只放行查询。为增加模型和受控执行两个回环端口而暂存的 PowerShell 脚本在运行前被现场策略拒绝，显示 `SecurityError / UnauthorizedAccess`。现场核对的执行策略为 `Restricted`，SSH 配置未改动。待办公室系统维护方按认可流程审核仅对既有身份生效的端口变更。独立恢复也须另外核实：远程同事可通过易来后台观察状态，既往的关灯记录来自同一网关控制程序。请按实际来源记录后台状态、人工控制与实物观察。

适用于已经安装、配置并在线的 Yeelight Pro 网关。目标是在与网关同一局域网的电脑上复用接入程序，先完成只读现场验证，再推进单灯受控操作和模型影子评估。

这是一份交接说明，不代表办公室已经验收。接收端先读本文件、[AGENTS.md](../AGENTS.md)、[README.md](../README.md)、[验收边界](acceptance.md)，再读与当前步骤有关的代码。完整聊天记录不是运行依赖。

## 1. 现在做到哪里

| 部分 | 已有证据 | 办公室还需验证 |
|---|---|---|
| 局域网接入 | 空中枢已完成五类只读查询。办公室电脑重启前另实测连上 1 台网关，读到 13 个节点，其中 4 盏色温灯有电源、亮度和色温读数 | 重启后重新登录办公室 Windows，再次读取同一网关并核对清单。macOS 现场运行仍待验证 |
| 设备适配 | 有界 UDP 发现、TCP 清单读取、部分设备状态归一化、私有文件与摘要分离 | 新固件字段、完整设备能力、状态新鲜度、事件订阅与手动操作来源 |
| 实体控制 | 局域网采集入口只读；独立单灯电源工具已在模拟网关验证 | 现场绑定一盏灯、审批具体动作、实体观察、读回与恢复 |
| 决策模型 | DGX Spark 上已完成多轮 Qwen3.5-9B-Base＋决策头＋QLoRA 训练、重载、合成诊断和 mock 回放 | 真实场景输入适配、屋主偏好、概率校准和实际业务验收 |

真实物理控制命令截至本交接仍为 **0**。不要把 mock 控制、合成准确率或 TCP 连通写成实机控制已通过。

### 模型是否准备好了

已经有训练好的研究检查点，可以开始收集办公室任务和人的预期。影子评估时模型只给建议，由人核对。**无人值守控制仍待验收。**

2026-11-21，办公室工作线经训练用 Windows 登录 DGX Spark，使用 R21 的原版评分器、输入格式和 `checkpoint-1632` 对一条已有的冻结合成样例做了单次推理。八项候选概率通过归一化检查，首选与预设答案一致。此次真实办公室样例数和实体控制命令数均为零。R21 的 600 次冻结评测输入都给出了布尔值 `state_fresh` 和 `active_manual_override`。办公室的两份历史快照能提供灯的电源、亮度、色温、在线标志以及传感器照度。状态新鲜度和手动覆盖仍待核实，生成真实评分输入时应保留未知。

- 第 27 轮新增覆盖组的新合成题为 **528/528** 个状态在四种候选顺序下全对；包含历史题及新增训练回测的汇总为 **3129/3130** 个状态、**12135/12136** 次呈现正确。这不是独立真实家庭测试集。
- 仍有一个“灯已关、请求关灯”状态在特定顺序下错误建议再次关灯，而且置信度超过 99%。模拟执行层拦下了无须执行的动作，模型错误仍保留。
- 第 28 轮不训练，只做固定检查点诊断。第 27 轮模型在 32 个新状态、每状态 16 种顺序下，31/32 个状态全对（511/512 次呈现）；有一次应该开灯却选择保持。原来的错误在原顺序下仍能复现。
- 第 27 轮原流程因 swap 保护中止，后续独立 D2 流程补全诊断，原失败不改写。质量门槛也没有全过；**第 21 轮仍是保留的研究候选**，不是生产模型。不能把最新检查点默认升级为部署版本。
- 当前研究是八类灯光相关候选：开灯、关灯、阅读预设、保持、人工回退、刷新状态、不支持、澄清。它不是已覆盖全部窗帘、空调、场景联动的通用家庭控制器。
- 下一项训练对照拟保持 208 条训练记录、2,496 步及各候选位置曝光次数，只改变部分候选排列共享方式；目前仅 CPU 设计核对通过，尚未启动该轮训练。

**办公室输入缺失专项（2026-11-21）。** R21 在 DGX 上测试了 8 个合成单灯场景，每个场景使用 4 种候选顺序。两次运行共评分 352 次，其中包含重复验证的 32 次基线。保持其他输入相同时，明确写明灯状态过期，32/32 次建议刷新。仅将新鲜度改为 `null` 或删除该字段，两种写法各有 24/32 次建议开关灯，均未建议刷新。在 16 次传感器触发的呈现中，明确存在手动覆盖时全部建议保持；覆盖状态未知时有 8 次建议开灯。把未知写成 `null` 或省略对应字段，配对比较中的首选动作一致。本次真实办公室请求数、训练步数和实体命令数均为零。

办公室同事在一盏灯的后台页面看到了最后操作时间和动作。该页未显示操作来源，也未显示独立的设备上报时间或状态更新时间。本次影子评估将这条记录作为操作历史，设备状态新鲜度和手动覆盖状态均保留为未知。若以后从其他渠道读到操作来源，还需结合覆盖规则及有效期判断手动覆盖当前是否生效。

完整证据：[repo 追踪页](home-training-tracker.html)、[同一 ShareOne 追踪页](https://s.shareone.vip/s/home-training-tracker)。权重、训练数据、逐条输出、运行回执均在原训练机/外部运行目录，不在 Git；克隆仓库不会下载模型。框架为 ms-swift 监督决策训练，不称为 Microsoft Decision-1 完整复现或已经完成 RLCD。

### 当前模型输入与输出

输入由家庭配置、目标灯状态、传感器数据、用户请求或触发原因、明确决策规则和八个候选组成。训练评分器将完整嵌套状态序列化成文本，通过 `messages` 传入，另提供 `kinds=[choice]`、`questions` 和 `options`；正确标签不进入推理输入。第 27 轮表示还附加照度/区间端点相对阈值的三项数值比较事实，不提供正确动作。

模型一次前向输出与候选顺序对应的 `probs` 数组。评分器先按原始 argmax 记录所选候选，不能把执行层拦截后的结果反算成模型答对。动作 ID 和具体设备参数由程序把候选与已核实的家庭配置对应起来；模型不直接生成自由格式的设备 API 命令，也不输出一段自然语言推理。向用户解释结果时，区分模型的概率输出和 Astra 根据输入作出的说明。

现场的 `profile.private.json` 目前仍不是可直接喂给研究评分器的完整输入：用户偏好、范围、规则、新鲜度和手动覆盖等必须核实或保持未知。八类合成输入合同不代表所有现实未知情况已有模型验收。原始概率尚未校准，不能将其当作正确率或权限。

## 2. 交接什么，以及如何分工

**唯一交接入口是本文件。** 所需的局域网源码、轻量启动脚本及依赖锁文件随本文件一起提交到仓库；另一台电脑克隆仓库后，在目录内新开 Astra 会话即可。不需要另取 ZIP 或完整 session。之前的 ZIP 是发布前的临时快照，不再作为正式交接版本。

**新电脑从第 4 节 A–C 开始。** 公共仓库提供回环自检、同 LAN 只读发现与清单采集，以及第 6 节的三快照离线比对。人在办公室时可直接在网关所在 LAN 的电脑上运行；Mac 远程借用办公室 Windows 时，才需要先恢复 SSH 公钥登录。第 4 节 D 的 `shadow-input` 和第 6 节的 `ldm-lamp` 记录的是办公室专用工具，源码与入口尚待同步。

### 2026-11-24 两端 Codex 交接记录

Mac 和训练用 Windows 的项目会话已通过 A2A 完成一次双向通信。Mac 按 Windows 工作目录核对了目标会话，Windows 会话回信确认了本文件路径、共同的 Git 提交 `e08f644` 及第 28 轮诊断回执。两端工作区另有各自的未提交改动。训练用 Windows 可通往 DGX，办公室 Windows 位于灯具网关所在的局域网。

| 负责端 | 已核实 | 接下来做什么 |
|---|---|---|
| Mac · 办公室接入 | 11 月 23 日现场脚本报告 SSH 服务和端口正常。24 日用已获准保留至测试结束的独立 Mac 登记打通网络，恢复了先前放行的 Mac 地址。重启该客户端后登记和地址一致，办公室 SSH 主机密钥匹配，服务器仍拒绝公钥认证 | 由办公室 Windows 操作者核对该机看到的 Mac 身份、来源地址、已装公钥和 OpenSSH 日志。实际登录后，再只读核对网关与灯具数量 |
| 训练用 Windows · 模型研究 | Windows 会话复核了第 28 轮封存回执。第 27 轮模型在新合成题的 512 次呈现中答对 511 次，有一次应开灯却选了保持。保留第 21 轮研究候选 | 维护原有训练记录。准备办公室影子评分时，对齐检查点、输入格式与评分器，保留状态新鲜度和手动覆盖的未知值 |

**下一次需要现场配合的是单灯指认。** 远程只读复测通过后，请同事手动切换并复原一盏可单独观察的灯，Mac 同时读回核对设备。完成指认后，再按第 6 节取得本次具体动作的确认，发送一次电源命令，观察并恢复。到本次交接为止，向办公室真实硬件发送的控制命令为 **0**。

Mac 已准备好三份现场快照的离线比对工具，操作见第 6 节。11 月 22 日的 R21 自然语言诊断覆盖 13 种合成表达、两种灯状态、四种候选顺序，共 104 次呈现。在同一个合成房间、灯关闭时，“太暗”在四种候选顺序下都选开灯，“身体冷”四次都选保持。相同初始状态下，要求调亮时两次选开灯、两次选澄清。这组结果没有涵盖创建定时或感应规则。

**11 月 24 日，两端联合验证“现在开灯”和“以后按规则开灯”。** Windows 端在 DGX 上用保留的 R21 给 16 条新合成表达评分，每条换四种候选顺序。初始灯关闭、没有既有规则，八项候选里没有创建规则。另有 8 次参考评分复现了 11 月 22 日的原始结果。Mac 独立核对了 DGX 诊断回执的摘要。

| 请求 | 32 次呈现的原始首选 | 解释 |
|---|---|---|
| 现在开灯 | 32 次开灯 | 8 条表达在四种顺序下均命中 |
| 设置未来定时或感应规则 | 14 次不支持、17 次保持、1 次澄清 | 即时写灯建议为 0。按预先约定的“不支持”判分，定时配置命中 11/16、感应配置命中 3/16。8 条表达中有 3 条随候选顺序改变首选 |

该轮只做评分，训练步数和实体命令数均为 0。配置请求应单独处理；当前系统不能把“保持”反馈成“规则已建好”。这些合成结果仅覆盖本轮设定的灯状态和请求。

两端把后续已验证的进展追加到本节，注明负责端、日期和验证结果。训练目录和 ShareOne 追踪页由原训练会话维护。

完整 session 仅在追查某个历史决定时作为私有参考。它包含旧路径、已被替代的尝试及可能的私人信息；复制聊天记录也不会复制代码、依赖、权重、网络连接或登录状态。官方 `codex resume` 说明的是恢复已保存的聊天，不能把它当作跨电脑部署包：[Codex CLI 文档](https://learn.chatgpt.com/docs/codex/cli)。本次不导出或提交完整 session，也不复制 `.codex` 登录信息或 SSH 私钥。

### 获取代码

首次使用，在准备存放项目的目录执行：

```bash
git clone https://github.com/sudoprivacy/local-decision-models.git
cd local-decision-models
git rev-parse HEAD
```

已有 checkout 时，先检查 `git status --short` 和当前分支；在干净的 `main` 上用 `git pull --ff-only` 更新。存在本地改动时保留改动，另建 checkout 或先正常协调，不做强制 reset。现场回执记录实际提交号。以下文件应随提交齐全：

- `scripts/home_lan.py`、`scripts/home_lan.py.lock`
- `scripts/compare_lamp_observations.py`（三快照离线比对，只需 Python 标准库）
- `src/ldm/yeelight.py`、`yeelight_discovery.py`、`home_connect.py`、`home_profile.py`
- 同目录 `__init__.py`、`contracts.py`、`data.py`、`home.py`、`home_mock.py`

## 3. 办公室先准备这几件事

1. 网关已入网、在线；由有权操作该环境的人在易来 App 中一次性开启“局域网控制 → 第三方控制”。本程序不能自动开此开关。开好后，这条局域网读取路线不再需要登录易来、MCP 授权扫码或云端凭据。
2. 电脑与网关在可互通的局域网内。相同 Wi-Fi 名字不保证同一广播域；检查访客网络、AP/客户端隔离和 VLAN。支持的自动发现范围是已连接的 RFC1918 私有 IPv4 网段。
3. 在办公室电脑上运行 Astra 和连接脚本。电脑只承担局域网连接时，无须 DGX、CUDA 或 9B 模型；模型迁移/远程评分是另一个步骤。若由原电脑远程操作，另建已授权的远程访问通道，不能假定两地 LAN 自动互通。
4. macOS 若提示本地网络访问，允许实际运行脚本的终端/应用；按具体网络诊断防火墙，不通过关闭全局防火墙排障。发现使用 UDP 1982；只读查询使用 TCP 65443。
5. 接入测试期间让电脑保持唤醒。长期运行、防休眠、重启恢复及服务托管在现场验证后再安排；这份脚本是单次执行，不是常驻服务。

## 4. Mac 上的最短执行路径

下面命令在**克隆的仓库根目录**执行。不要照搬原 Windows 的盘符或原家庭的 IP。办公室接入使用本节的 `home_lan.py` 入口，不需要先安装完整训练环境或依赖其他工作区未提交的 CLI 改动。

### A. 安装轻量运行依赖并自检

已有 `uv` 可直接使用；否则依据 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)安装。已有 Homebrew 的 Mac 可执行 `brew install uv`。脚本声明 Python 3.13、pydantic、psutil，锁文件固定解析结果；首次运行需要下载缺少的解释器/包。

```bash
uv --version
uv run --locked --no-project --script scripts/home_lan.py self-test
```

成功返回 `status=passed`、`scope=synthetic_loopback_only`、`write_rejected=true`、`training_stack_imported=false`、`physical_commands_sent=0`。它只启动本机模拟网关，读取五类数据并确认写入被拒绝，不广播办公室网络，也不操作真灯。

不要为此先运行整仓库 `uv sync` 或下载训练权重。此脚本利用 [uv 的独立脚本依赖环境](https://docs.astral.sh/uv/guides/scripts/)，复用同一套局域网代码，不加载 PyTorch、Transformers 或 PEFT。首次安装完成后，`--offline` 可以限制 uv 后续不访问包源；这与脚本对局域网网关的访问是两回事。

### B. 自动发现并只读连接

```bash
uv run --locked --no-project --script scripts/home_lan.py connect \
  --root "$HOME/local-decision-models-runtime/office-yeelight"
```

新办公室使用新的外部运行目录。不要复制原家庭的 `gateways.private.json`、IP 或身份映射来初始化。运行目录必须位于源码目录外。

期待顶层 `status=read_only_connected`，`gateways_discovered` 与 `gateways_connected` 符合现场数量，`physical_commands_sent=0`。再检查每个网关的 `configuration.status`；连接成功不保证所有状态字段都能归一化。发现多个中枢会分别保存，不能直接合并成同一个家庭。

退出码：`0` 为全部只读连通；`2` 为未发现、发现不完整、部分连通或本地 API 不可用；`1` 为结构化配置/存储等错误。查看具体 `status/error_code`，不要把所有非零结果都解释成“第三方控制没开”。

多网卡时可选**这台电脑的局域网 IPv4**，不是网关 IP：

```bash
uv run --locked --no-project --script scripts/home_lan.py connect \
  --root "$HOME/local-decision-models-runtime/office-yeelight" \
  --interface <本机局域网IPv4>
```

已从现场网络信息确认网关 IP 时，可单独检查 TCP 清单，判断是否只有广播受阻：

```bash
uv run --locked --no-project --script scripts/home_lan.py inspect --host <网关IPv4>
```

`inspect` 只输出四类清单数量，不产生完整连接档案，不能代替自动发现及五类查询的验收。上面的尖括号是占位符，替换成实际地址后再执行。

### C. 数据留在哪里

运行目录中的 `home-connection-receipt.json` 是摘要；`gateways.private.json`、`gateways/<连接ID>/inventory.private.json` 和 `profile.private.json` 是私有连接、设备及配置记录。真实名字、地址、标识和逐条状态留在现场受控目录，不提交 Git，也不上传 ShareOne。

这里只取得顺序读取的快照，不是原子快照。接收时间不是设备事件发生时间；`state_fresh` 仍为未知，不能默认设成 `true`。开关电源不等于设备在线，最近没有移动不等于无人；灯组/情景名称不等于完整动作或成员定义。

### D. 办公室专用版本：用已保存的证据准备一条影子案例

在办公室版本中，先看 `home_lan.py --help` 是否列出 `shadow-input`。使用公共仓库版本时，可以把下面的案例 JSON 和对应快照保存在仓库外，待该子命令随源码交付后再生成评分证据。

`shadow-input` 只读本地案例和可选的网关快照。每条案例在仓库外使用一个私有目录，其中的 `case.private.json` 可以先只记录后台操作。下面的灯名和时间是示例。

```json
{
  "reported_target": "示例灯",
  "last_operation": {"action": "off", "displayed_time": "12:34"}
}
```

```bash
uv run --locked --no-project --script scripts/home_lan.py shadow-input \
  --case-dir "$HOME/local-decision-models-runtime/shadow-cases/case-01"
```

等收到实际请求，再添加 `"user_request": "请求原话"`。传感器触发用 `"trigger": "sensor_update"`。人的期望动作另存于盲评表。已有私有映射确认了实物时，将所选网关档案中的完整节点 `ref` 填入 `target_ref`，同一命令可加 `--profile <该网关的 profile.private.json 路径>`。名称相同、只有一盏候选灯、或看到一次后台操作，均不足以绑定节点。

命令在案例目录生成按内容摘要命名的 `shadow-evidence-*.private.json`，保留原始叙述和历史快照值。终端只返回覆盖情况、缺项和命令计数。相同输入得到同一个证据文件；修改案例或快照会生成新版本。网关接收时间、最后操作时间和设备上报时间分别处理。此步骤只准备证据；实际模型评分和与盲评答案的比较在后续进行。轻量交接包使用此子命令时需包含 `src/ldm/home_shadow.py`。

## 5. 常见结果如何处理

| 结果 | 下一步 |
|---|---|
| `incomplete_lan_handoff_source` | 代码包缺文件；核对快照清单，不用猜测的替代实现继续 |
| `gateway_no_active_lan_interface` | 核对电脑地址、掩码、网卡在线及私有 IPv4；必要时指定本机网卡地址 |
| `no_gateway_discovered` / `discovery_incomplete` | 核对同 LAN、广播、权限、隔离、网关在线；已知 IP 时用 `inspect` 区分 UDP 和 TCP 问题 |
| `local_access_unavailable` / `local_api_unavailable` | 分别检查第三方控制、TCP 65443 可达性和固件；不反复走旧的扫码/SMS 登录路线 |
| `partially_connected` / `identity_conflict` | 按网关逐一核对；不要凭重复身份或模糊名字选一个去控制 |
| `configuration.status=unavailable` | 原始读取可能成功但格式映射失败；保留私有回执，按协议补适配，不捏造缺失字段 |
| 清单为空 | 与现场实际安装对照；连通不等于网关下有可操作设备 |
| `gateway_connection_profile_busy` | 检查同一目录是否还有连接进程；确认没有之后再处理遗留锁，不启动并行写同一档案的任务 |

之前同一台测试网关关闭第三方控制后，UDP 仍能发现、65442 加密通道仍响应、65443 读取失败；重新开启后恢复。**65442 能连接不代表已经取得加密凭据或可以直接使用加密控制。**

完整自动化规则、情景动作和灯组成员信息的 LAN 覆盖不完整。缺失保留 `null/unknown`。厂商说明及已查官方接口指向经账号授权的云端查询，实际账号响应和工具映射仍待验证；不要因此宣称日常灯光控制必须走官方 MCP，也不要宣称免云端已经导出全部配置。详见 [能力证据](yeelight-capabilities.json)。

## 6. 从只读到控制，再到模型

按以下顺序推进，可与原训练会话并行：

1. **只读现场验收。** 保存代码快照身份、操作系统、机型/固件、发现情况、五类查询数量、映射覆盖及未知项。私人标识不放公开报告。
2. **单灯受控操作。** 现场确定一盏普通灯、准确目标、允许动作及初始状态；使用下文的独立单灯工具，核实现场网关对单节点电源报文的响应。先完成具体可审阅的目标/参数和回退方案，在当前用户授权范围内取得所需的动作确认，再执行一次、读回并观察实体效果，最后恢复约定状态。不要通过放宽 `YeelightReader` 白名单、把 mock 的地址改成真实 IP，或把训练分数当作授权来接通写入。
3. **状态链路。** 验证实际设备的电源/在线含义、报告时间、状态刷新、手动变化和已有自动化冲突。多房间、群组或情景操作等到范围和成员确定后再做。
4. **模型影子评估。** 对真实任务记录输入和人的预期，模型只建议。模型检查点、预处理表示、候选定义和评分器须作为一组指定并校验；不能把 R21 的原始输入格式与 R27 的数值关系格式互换。权重传输或访问 Spark 评分需要单独连接，没有已发布的模型 HTTP 服务可假定存在。
5. **再决定是否接自动执行。** 真实偏好覆盖、错误分析、状态与权限门槛、人工恢复和业务验收完成后另行决定。现阶段不开无人值守自动控制。

第 1、2 步不依赖决策模型先训练完。办公室可以先验证“我明确要求操作这盏灯 → 正确执行并读回”；这与“模型自行判断何时开灯”是两个验收问题。

### 单灯指认与试验

`ldm-lamp` 用于现场验收一盏已指认的普通色温灯（节点类型 2、产品类型 3）。它复用局域网发现和协议收发，写入报文只有一个节点的布尔电源字段 `p`。入口独立于 `home_lan.py`、研究 API 和模型。

2026-11-21 在办公室 Windows 上用回环模拟网关验证了跨进程互斥、回执丢失后读回和重复执行拦截。一次操作加一次恢复共发出两条模拟命令，四盏模拟灯最终状态均与起始状态一致，实体命令为零。现场固件响应、实际灯具变化和手动恢复仍待核实。

**现场绑定。** 选一盏容易观察、具有独立手动开关的灯。让现场人员手动切换并复原，对照三个时点的读数核实目标节点、房间和其他灯。若多个节点同时响应，先查清联动。完成指认与手动恢复后，由部署管理员在现场机器单独配置策略。

用同一个 `connect --root` 目录读三次，分别在手动切换前、切换后和复原后采集。每次确认 `read_only_connected` 和配置读取成功，把同一网关刚生成的 `profile.private.json` 复制到 Git 外新建的本次案例目录，依次命名为 `before.private.json`、`toggled.private.json` 和 `restored.private.json`。在保存了这三份文件的电脑上运行：

```text
python scripts/compare_lamp_observations.py <本次案例目录>
```

工具只读本地文件，比较三份快照中全部类型 3 色温灯的电源、亮度和色温。仅一盏灯改变电源、其余候选灯读数稳定且最后全部恢复时，工具会在案例目录写入私有候选编号和三份快照摘要。只有网关读取时间递增、候选集合一致且均在线时才会产生候选。现场人员仍需目视确认实物和其他灯具，对照房间信息后才能登记策略。成功比对本身不会发令或授权。

11 月 24 日，Mac 和训练用 Windows 都通过了同一组 9 个合成比对用例。单灯切换并恢复产生一个候选，两灯联动、没有变化、未恢复、亮度变化、离线、网关不一致、缺灯和重复快照均未产生候选。

**以下策略和命令适用于已有 `ldm-lamp` 的办公室版本。** 使用公共仓库的现场人员完成上面的比对和目视确认后，保存私有回执即可。办公室版本的操作者接手单灯试验。

- Windows 使用系统 ProgramData 下的 `LocalDecisionModels\single-lamp`；Unix 使用 `/etc/local-decision-models/single-lamp`。目录下放置 `policy.private.json` 并建立 `state/` 子目录。策略目录及策略文件只允许管理员修改；执行账号需要读取策略并独占写入 `state/`。用本机文件权限或 Windows ACL 限制其他账号访问。
- `gateway_identity` 来自现场 `gateways.private.json` 的网关身份键（大写 MAC 加斜线和 DID）。从同一网关的拓扑和房间清单取已指认灯的精确整数节点 ID 和房间 ID。大整数用能够保留 64 位整数精度的编辑方式。不要按名字推测 ID。
- 管理员配置 `owner_token_sha256` 为主人持有的高熵凭据的 SHA-256 小写十六进制摘要。可沿用已签发的本地主人凭据，或用密码管理器生成新的随机凭据（至少 32 个随机字节）。工具只读终端隐藏输入或标准输入，调用参数不包含凭据。现场策略与凭据均留在 Git 外。

以下为不可执行的策略样例，两个确认标志须由现场核实后分别设为 `true`。

```json
{
  "gateway_identity": "02:00:00:00:00:01/synthetic",
  "room_id": 201,
  "node_id": 101,
  "physical_target_confirmed": false,
  "manual_recovery_verified": false,
  "owner_token_sha256": "<现场主人凭据的 SHA-256 摘要>"
}
```

**一次验收。** 已安装项目可使用 `ldm-lamp`。使用交接包的 Windows 独立解释器时，把同版本 `src/ldm/lamp_control.py` 随源码放在 `ldm` 目录，在该包的 `src` 目录用能导入它的 Python 执行 `python -m ldm.lamp_control`。Windows 嵌入式 Python 使用 `._pth` 文件；可在独立工具环境的 `python313._pth` 中加入该源码 `src` 的绝对路径。先运行 `status` 核对入口和授权。以下动作均由持有主人凭据的操作者执行。

1. `ldm-lamp prepare on` 或 `ldm-lamp prepare off`。核对私有策略中的那盏灯，查看所请求的电源状态、恢复状态、试验 ID 和截止时间。已在目标状态时返回 `no_change`。一次试验只有五分钟有效期；新准备会替换尚未执行的旧计划。
2. 取得对本次动作的明确确认，再运行 `ldm-lamp apply --confirm <试验ID>`。每一步都重新发现唯一网关，检查实时读取的房间、节点身份、产品类型、在线标志和电源/亮度/色温。每次最多发送一次电源设置。即使响应超时也只读回；`last_write_acknowledged=false` 且 `status=applied` 表示读回与预期一致，动作归因和实体效果仍需现场观察。
3. 现场确认只有目标灯发生预期变化后，执行 `ldm-lamp restore --confirm <同一试验ID>`，确认读回并目视核对恢复。若亮度、色温或其他现场条件发生变化，交给现场人员手动处理。
4. `ldm-lamp status` 可检查运行结果。出现 `manual_recovery`、中断后停在 `applying/restoring`，或已应用的计划过期时，先检查实物，使用独立手动路径恢复原电源、亮度和色温，再运行 `ldm-lamp manual-close --confirm <试验ID>`。该命令只读回并核对原状态。保留 `state/trials.sqlite` 与 `operation.lock`，供跨进程互斥、重试去重及审计使用。

`write_attempts_upper_bound` 计入网络发送前已持久化的预留次数。断电、中断或响应丢失时，结合读回与实体观察单独记录确认的真实效果。网关的读取时间不能证明设备自身的上报时间。此明文局域网协议依赖受信任的现场网络；发现身份用于匹配已登记的网关。

## 7. 给接手办公室工作的 Codex 会话

复制以下内容到在仓库目录中新开的会话：

> 请从 docs/office-yeelight-runbook.md 接手办公室 Yeelight 接入，按文档检查版本、运行自检并完成只读发现；接着准备单灯受控验证。现场真实记录留在仓库外，模型先只给建议，训练由原会话继续。请按 runbook 的边界自主推进，并记录现场验收结果。

## 8. 现场回传格式

给原会话返回一份精简摘要即可，真实明细继续留在办公室：

```text
代码身份：Git 提交号 / 是否有现场修改
环境：OS、Python、uv 版本；网关型号和固件
自检：通过/失败；错误代码
只读：发现数、连接数、五类数量、配置映射状态、仍未知的能力
状态链路：是否验证新鲜度、手动操作和已有自动化影响
单灯：尚未实现/待确认/已执行；读回和实体观察；是否恢复
物理命令：真实次数（不要沿用初始的 0）
模型：未接入/仅影子；明确检查点与表示版本
下一步：具体阻碍或下一项验证
```

源码的 Windows/隔离环境验证只能证明交接代码可运行，不证明 macOS 或办公室实机验收已通过；接收端必须补现场回执。公共追踪页继续由原工作线在审阅汇总结果后更新同一个 share。

交接准备验证（2026-11-19）：轻量脚本在独立 Python 3.13 环境通过本机 socket 自检，只安装 6 个解析后的依赖包，未加载训练框架；原局域网读取、自动发现及配置归一化相关测试 **57 passed**。未在此次交接准备中访问真实网关或启动训练。

仓库发布验证（同日）：从 Git 暂存树导出干净副本，独立脚本自检通过；该副本全量离线测试 **90 passed**，Ruff 检查及 34 个 Python 文件格式检查通过。验证未使用源工作区未提交的文件；macOS 和办公室实机仍待现场验收。

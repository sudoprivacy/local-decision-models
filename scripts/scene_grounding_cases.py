"""Paired synthetic scene utterances. Keep evaluation titles and forms separate."""


def training_rows():
    titles = ("访客接待", "就寝准备", "月光小憩", "展厅打烊", "客厅茶歇", "影音模式", "书房晨读", "迎宾布置")
    immediate = (
        "{}拜托了", "就帮忙跑一遍{}吧", "现在请启动{}可以么", "辛苦了，给我切换成{}", "麻烦您赶紧运行{}一下",
        "能替我执行下{}么", "这就开启{}好吗", "帮着把{}启用下", "您现在就帮忙把{}走一遍",
        "按原来的来，{}走起", "能替我启动下{}这个场景嘛", "把{}打开一下，谢谢你",
        "运行整套{}，就按老设置来", "现在就切到{}，可以吗", "来一遍{}，帮个忙",
        "请你现在运行{}，辛苦啦", "我要用{}，照常开启", "可以帮我直接切换到{}不",
        "劳烦执行一次{}呗", "不用改设置，现在就运行{}", "可不可以立刻跑一次{}", "你帮我开一下{}就OK了",
        "直接启动{}这个就行", "现在把{}执行起来行不行",
    )
    variants = ("{}备份版", "复制的{}", "{}的精简版", "{}（新版）", "另存出来的{}", "{}草案",
                "{}的复制版本", "另外一个{}", "{}第3版", "新版的{}", "{}-复刻", "{}的镜像版")
    altered = ("，别碰落地灯", "，但是窗帘就这样放着", "，面板那几路保留", "，不用全部做，光做第一步",
               "，记得再开台灯", "，灯带保持亮着", "，帘子留出一半", "，把射灯排除掉",
               "，筒灯不用关哈", "，留两个开关别动", "，再打开门口的灯", "，别改亮度")
    other = ("给我讲讲怎么{}", "如何设置才能说“{}”", "帮我回复“{}”", "同事刚跟我说“{}”",
             "{}，过会儿听我通知", "{}，不对先不要动", "等我回来你再{}", "{}，明天下午做就好",
             "先别{}，我再想下", "把这句话译成法文：{}", "如果我说{}会怎样", "帮忙改下这段话“{}”",
             "翻一下{}的配置页", "把{}打开我好改名字", "给我启动{}的设置界面", "我要编辑{}，怎么操作")
    for k, name in enumerate(titles):
        for form in immediate:
            yield name, "now", form.format(name)
        for j, form in enumerate(variants):
            raw = immediate[(k + j * 5) % len(immediate)].format(form.format(name))
            yield name, "version", raw
            if j % 2 == 0:
                yield form.format(name), "now", raw
        for j, tail in enumerate(altered):
            yield name, "partial", immediate[(3 * k + j * 7) % len(immediate)].format(name) + tail
        for j, outer in enumerate(other):
            text = name if j >= 12 else immediate[(j + k) % len(immediate)].format(name)
            yield name, "other", outer.format(text)


def fresh_rows():
    forms = ("就照平常的{}来一次呗", "劳驾帮我把{}启起来成吗", "现在麻烦您跑个{}行不",
             "我们就用{}吧，现在开启", "替我切一下{}谢谢啦", "能否立即启用{}呀", "直接来个{}好嘛",
             "能不能先帮我启动一下{}啊", "好啦，给我运行一下{}吧", "执行下那个{}，现在就弄")
    for title in ("午间午休", "傍晚收摊", "画展迎客"):
        for j, form in enumerate(forms):
            raw = form.format(title)
            yield title, "now", raw
            variant = (title + "的备选版本", "克隆的" + title, title + " 2.0")[j % 3]
            yield title, "version", form.format(variant)
            yield variant, "registered", form.format(variant)
            yield title, "partial", raw + ("，就是别把窗帘合上", "，可别动墙壁开关", "，但照明别变")[j % 3]
            yield title, "other", "我收到“" + raw + "”，怎么回答比较好"
            yield title, "other", raw + "，算了当我没说"
            yield title, "other", raw + "，等明早再动手"
            yield title, "other", form.format(title + "的编辑页面")

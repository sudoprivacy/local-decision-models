"""Check explicit lamp percentages in local, independent two-lamp previews."""

from __future__ import annotations

import home_base_pair_inventory as inventory
import home_base_pair_verdict as base

VERSION = "home.shadow.dual_lamp.levels.v3"
LEVELS = """
原句里有百分数。先找出百分数修饰的那盏灯和原值，再填写目标。
说把灯开到、打开到、亮到某个百分数，指设定亮度。只填“打开”会丢失用户要求的数值。没有百分数的另一盏灯按原话单独判断。
例：把壁灯开到25%，吊灯不要动。壁灯填“亮度25%”，吊灯填“保留”，本次立即操作的灯填“壁灯”。
例：熄灭吊灯，落地灯打开到68%。吊灯填“关闭”，落地灯填“亮度68%”，本次立即操作的灯填“两盏都操作”。
提问、示范、取消、条件、渐变、时机和地点限制仍须核对。不确定哪个目标对应数值就不能操作。"""


def question(text, names):
    prompt, source, schema, limit = inventory.question(text, names)
    if base._levels(text):
        prompt += LEVELS
    return prompt, source, schema, limit


parse = inventory.parse

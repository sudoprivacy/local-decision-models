import json
import unittest

from check_employee_restore import restore_complete


class RestoreMessageTests(unittest.TestCase):
    def setUp(self):
        def raw(content, **more):
            return json.dumps(dict(data=dict(content=content, additional_kwargs=more)))
        self.raw = raw
        self.rows = [
            (10, "human", "a", raw("关闭测试灯")),
            (11, "ai", "b", raw("网关确认", office_power_ack_for="a")),
            (12, "ai", "lamp-readback:a", raw("测试灯 · 指令已核实")),
        ]

    def complete(self, rows):
        return restore_complete(rows, "关闭测试灯", "测试灯")

    def test_late_result_only_closes_the_same_turn(self):
        self.assertTrue(self.complete(self.rows))
        for length in range(3):
            self.assertFalse(self.complete(self.rows[:length]))
        for index, column, different in (
                (0, 1, "ai"), (0, 3, self.raw("打开测试灯")), (1, 1, "human"),
                (1, 3, self.raw("网关确认", office_power_ack_for="stale")),
                (2, 0, 13), (2, 2, "lamp-readback:other"),
                (2, 3, self.raw("另一盏灯 · 指令已核实")), (2, 3, self.raw("测试灯 · 还需核对"))):
            rows = [list(row) for row in self.rows]
            rows[index][column] = different
            self.assertFalse(self.complete(rows))
        self.assertFalse(self.complete(self.rows + self.rows[:1]))

    def test_sync_reply_still_requires_state_evidence(self):
        self.assertFalse(self.complete([self.rows[0], (11, "ai", "c", self.raw("测试灯 gateway_ack"))]))
        self.assertTrue(self.complete([
            self.rows[0], (11, "ai", "c", self.raw("测试灯 power_observed gateway_ack"))]))

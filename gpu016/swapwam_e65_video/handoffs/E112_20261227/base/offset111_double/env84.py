"""E84 research single-task simulator with guarded handoff and E83 battery interface."""
from env83 import Visual83,Capacity
class Visual84(Visual83):
    def __init__(self,case,*,kg=None,capacity=None):
        super().__init__(case,'guard84',kg=kg,capacity=capacity)
    def handoff_report(self):
        return list(self.env.e.audit81.changes)

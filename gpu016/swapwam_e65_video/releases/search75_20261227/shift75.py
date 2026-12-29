"""One new order on one previously flown line. Only the judge specifies placement."""
from shift73 import Shift73
class Shift75(Shift73):
    def __init__(self,*,where,controller,pace,view='no_render'):
        if where not in ('old','left','right') or controller not in ('plus','minus','static','dark') or pace not in (3.,4.5,6.):raise ValueError('scenario')
        self.where75=where;self.rule75=controller;self.pace75=float(pace)
        super().__init__('R3389476488',orders=1,view=view)
    def reset(self,*,seed=None,options=None):
        o,info=super().reset(seed=seed,options=options)
        self.match.update(modifier='E75-single',where=self.where75,marker=self.rule75!='dark',controller=self.rule75,pace=self.pace75)
        return o,info
    def report75(self,a):
        q=self.report73(a);s=self.e.survey
        if self.book.delivered:assert s.lock and self.e.scene75['confirm'][1]<=2.5
        return dict(**q,confirmed=s.lock,frames=len(s.images),first=s.log[0][0] if s.log else None,scene=self.e.scene75,approaches=self.e.approaches)

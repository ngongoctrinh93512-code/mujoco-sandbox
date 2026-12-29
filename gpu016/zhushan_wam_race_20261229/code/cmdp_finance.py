"""External full-cycle accounting, independent of safety gating and training rewards.

One row represents a single pack through landing, BEFORE adding exchange time.
The caller passes only credited kg. Keep time and energy even when kg is zero.
All rates are scenario projections in yuan per wall-clock hour, not invoices.
"""
from math import isfinite, fsum
from typing import NamedTuple

class Case(NamedTuple):
    fare_t: float = 164.48169275842278
    wage_h: float = 40.005397789686
    wear: float = 10.66
    fuel: float = 8.0
    grid_kwh: float = 0.
    swap_s: float = 120.
    single_port: bool = False
    recharge_s: float = 540.

BASE = Case()
REF_WH = 41.*52.*.65
SCENARIOS = {
    'primary': BASE,
    'bottleneck': BASE._replace(single_port=True),
    'fast_charge': BASE._replace(single_port=True,recharge_s=480.),
    'grid': BASE._replace(fuel=0.,grid_kwh=.7936234346310782),
    'swap90': BASE._replace(swap_s=90.),
    'b3': BASE._replace(wear=10000./3760.),
    'fare160': BASE._replace(fare_t=160.),
    'fare200': BASE._replace(fare_t=200.),
    'fare156_7': BASE._replace(fare_t=156.7),
    'time62': BASE._replace(wage_h=436./7.),
    'gap_low': BASE._replace(swap_s=71.3),
    'gap_high': BASE._replace(swap_s=370.2),
}
def _check(valid_kg,flight_s,wh,scenario):
    cfg=SCENARIOS[scenario]
    if not (isfinite(valid_kg) and valid_kg>=0 and isfinite(flight_s) and flight_s>=0 and isfinite(wh) and wh>=0):
        raise ValueError('Expected nonnegative finite kg, pre-swap seconds and Wh')
    if valid_kg>0 and flight_s<=0:
        raise ValueError('Positive deliveries need positive flight time')
    if cfg.fuel>0 and cfg.grid_kwh>0:raise ValueError('Fuel and grid mutually exclusive')
    return cfg

def rate(valid_kg,flight_s,wh,scenario='primary'):
    """Stationary rate for repeated identical pack cycles in yuan/hour."""
    cfg=_check(valid_kg,flight_s,wh,scenario)
    cycle=flight_s+cfg.swap_s
    if cfg.single_port:cycle=max(cycle,wh*cfg.recharge_s/REF_WH)
    return float((valid_kg*cfg.fare_t/1000.-cfg.wear-cfg.fuel-wh*cfg.grid_kwh/1000.)*3600./cycle-cfg.wage_h)

def turnover(valid_kg,flight_s,wh,scenario='primary'):
    """Audit one pack. Charge time overlaps the next pack's cycle."""
    c=_check(valid_kg,flight_s,wh,scenario)
    charge_s=wh*c.recharge_s/REF_WH
    base_s=flight_s+c.swap_s
    wait_s=max(0.,charge_s-base_s) if c.single_port else 0.
    total=base_s+wait_s
    revenue=valid_kg*c.fare_t/1000.
    grid=wh*c.grid_kwh/1000.
    time=c.wage_h*total/3600.
    costs=c.wear+c.fuel+grid+time
    net=revenue-costs
    return dict(scenario=scenario,valid_kg=float(valid_kg),flight_s=float(flight_s),wh=float(wh),
                swap_s=c.swap_s,charge_s=charge_s,wait_s=wait_s,cycle_s=total,
                revenue_yuan=revenue,wear_yuan=c.wear,fuel_yuan=c.fuel,grid_yuan=grid,
                time_yuan=time,cost_yuan=costs,net_yuan=net,rate=net*3600./total,
                kg_h=valid_kg*3600./total)
def _totals(items,scenario):
    if not items:raise ValueError('At least one cycle required')
    sums={k:fsum(r[k] for r in items) for k in items[0] if k not in ['scenario','rate','kg_h']}
    return dict(scenario=scenario,n=len(items),**sums,rate=3600.*sums['net_yuan']/sums['cycle_s'],
                kg_h=3600.*sums['valid_kg']/sums['cycle_s'])
def aggregate(rows,scenario='primary'):
    """Duration-weighted mixture of steady independent jobs, not one charger queue."""
    return _totals([turnover(*r,scenario=scenario) for r in rows],scenario)
def sequence(rows,scenario='bottleneck'):
    """Two packs, one charger, repeated ordered block. First cycle uses previous block's last pack.
    At each departure the other pack begins charging, in parallel with this cycle.
    No reordering, end-of-block depletion, or first-pack free lunch.
    """
    items=[turnover(*r,scenario=scenario) for r in rows]
    c=SCENARIOS[scenario]
    if not c.single_port:return _totals(items,scenario)
    previous=[r['charge_s'] for r in items]
    for i,r in enumerate(items):
        base=r['flight_s']+r['swap_s']
        wait=max(0.,previous[i-1]-base)
        time=(base+wait)*c.wage_h/3600.
        costs=r['wear_yuan']+r['fuel_yuan']+r['grid_yuan']+time
        r.update(wait_s=wait,cycle_s=base+wait,time_yuan=time,cost_yuan=costs,
                 net_yuan=r['revenue_yuan']-costs)
    return _totals(items,scenario)

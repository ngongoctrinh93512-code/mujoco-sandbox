"""Restricted to simulator diagnosis. Unmodified power, contact, onboard sensing and altitude logic."""
def test_grid(s):
    zero=(40.21,38.71,9.,78.,13.7,False)
    if s=='A0023_S0006':
        return [zero,(35.,35.,12.5,82.,13.7,True),(40.21,38.71,9.,78.,13.7,True)]
    if s=='A0060_S0047':
        return [zero]+[(h,h,v,78.,e,False) for h,v,e in [(45.,9.,13.7),(49.,9.,13.7),(52.,9.,13.7),(49.,6.,7.),(52.,4.,5.),(45.,4.,5.),(43.,6.,7.)]]
    assert s in ('A0058_S0132','A0060_S0030')
    return [zero]+[(h,h,v,78.,e,False) for h,v,e in [(36.,3.,6.),(36.,4.5,8.),(36.,6.,13.7),(39.,3.,7.),(39.,4.5,10.),(39.,6.,13.7),(42.,12.5,6.)]]
HARD=['A0023_S0006','A0058_S0132','A0060_S0030','A0060_S0047']

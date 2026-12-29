from pathlib import Path
def variant(tag,s,d):
    p=d/'protocol.md';p.write_text(p.read_text()+Path(tag+'.md').read_text())
    def edit(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    if tag=='guided':
        edit('5.-.46*max(0.,rem_eff-65.)','6.5-.52*max(0.,rem_eff-30.)')
        edit('+5.-float(uav_pos[2])','+6.5-float(uav_pos[2])')
        edit('rem_eff-65.)*.90*v_up','rem_eff-30.)*.98*v_up')
        edit('    scope={}',"""    put('z_hover_B = float(self._pad_B_pos[2]) + float(self._config.sling_length_m) + 3.0','z_hover_B = float(self._pad_B_pos[2]) + float(self._config.sling_length_m) + 6.5')
    scope={}""")
    else:raise ValueError(tag)
    return s


"""Predeclared, simulator-only, independent wind & bundle draws. No scoring during fit."""
def offset(rep):
    assert rep in (1,2,3)
    return 16540000+10000*rep
def expected(s,b,rep,sites,six):
    j=six.index(s) if s in six else 10+sites.index(s)
    return 12739000+100*j+17*b+offset(rep)
PRIMARY='boost/5B_full'
# All arms receive the frozen common single-lap option on the 3 recovery sites.
# Report without common intervention separately. No changes at site A0023_S0006.
ENDPOINTS=('six','twenty','first','shared')
CRITERION='Higher battery mean scheme A hourly net than every comparator, passes >= comparator, contacts <= comparator. No dropping failures.'


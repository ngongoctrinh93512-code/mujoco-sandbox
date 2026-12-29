"""Advance seeds by a fixed amount for every new trial. No subsampling after scoring."""
REPS=3
def offset(rep):
    assert 1<=rep<=REPS
    return 9250000+rep*10000
def expected(s,b,rep,sites,six):
    j=six.index(s) if s in six else 10+sites.index(s)
    return 12739000+100*j+17*b+offset(rep)

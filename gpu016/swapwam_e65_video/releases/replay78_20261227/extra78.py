"""Extension run in a fresh directory. No mutation of the first four comparisons."""
import run78,sys
from feedback78 import Follower
def make(arm,donor,completed):
    assert arm=='feedback'
    return Follower(donor,completed)
if __name__=='__main__':
    run78.Guide=make
    run78.run(sys.argv[1],'feedback',float(sys.argv[2]))

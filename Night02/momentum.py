from common import *
from build import build
from dbcrest import create as bd
from pulsebuild import make
def create(s,name):
    (D/(name+'.c')).write_text(s)
    (D/('train'+name+'.c')).write_text(s+'\n'+(D/'rollcrest.c').read_text())
    build(name);build('train'+name);bd(name);make(name)
def momentum():
    s=(D/'actorAxis.c').read_text()
    s=s.replace('double curve[6];double filt','double prevDemand;double curve[6];double filt')
    s=s.replace('static void phase(State*a, double speed,double omega,Phase*p){','''static void phase(State*a, double speed,double omega,Phase*p){
    double rise=speed-a->prevDemand;a->prevDemand=speed;
    int rising=rise>.00365 && speed>1.115;''')
    s=s.replace('if(a->v0>1.125 || (a->v0>1.123 && speed>1.141)){','if(a->v0>1.125 || (a->v0>1.123 && (speed>1.141 || rising))){')
    s=s.replace('a->v1=pace(a->v0,speed,a->filt);','a->v1=(a->v0<1.125 && rising)?levels[1]:pace(a->v0,speed,a->filt);')
    s=s.replace('if(k==11 && lead>.00001 && demand<1.837)return levels[k];','''if(lead<-.0018 && demand<levels[k]+.047)return levels[k-1];
        if(k==11 && lead>.00001 && demand<1.837)return levels[k];''')
    s=s.replace('if(k==5)dec=speed<.906;','if(k==5)dec=speed<.9255;')
    s=s.replace('if(k==0)dec=speed<1.104;','if(k==0)dec=speed<1.108 || (speed<1.14 && rise<-.00028);')
    return s
if __name__=='__main__':create(momentum(),'actorMomentum')


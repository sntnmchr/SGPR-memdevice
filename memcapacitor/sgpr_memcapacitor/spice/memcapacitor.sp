memcapacitor.sp
.option post ingold=2
.option method=bdf
.hdl './includes/memcapcitor_sgpr.va'


**** Circuit ****
X1 a1 a2 memcap tstep=1us
vim a2 0 dc 0


**** Power Supply ****
** paramaters **
.param SET_ON  = 10V
.param SET_OFF = -10V

**PZTデータ用電圧印加(RESET電圧(-10V) --> Vmax印加(1から9V) --> SET電圧(10V)を繰り返す)
vin a1 0 PWL(0us 0V, 250us 10V. 500us -10V, 750us 0V, 1000us 0.1V, 1250us 10V, 1500us -10V, 1750us 1V, 2000us 0V, 2250us 10V, 2500us -10V, 2750us 2V, 3000us 0V, 3250us 10V, 3500us -10V, 3750us 3V, 4000us 0V, 4250us 10V, 4500us -10V, 4750us 4V, 5000us 0V, 5250us 10V, 5500us -10V, 5750us 5V, 6000us 0V, 6250us 10V, 6500us -10V, 6750us 6V, 7000us 0V, 7250us 10V, 7500us -10V, 7750us 7V, 8000us 0V, 8250us 10V, 8500us -10V, 8750us 8V, 9000us 0V, 9250us 10V, 9500us -10V, 9750us 9V, 10000us 0V, 10250us 10V)


**** Control ****
.tran 0.2us 10250us
.print V(a1,a2) V(X1.q_out) V(X1.s_out) -I(vin) 


.end
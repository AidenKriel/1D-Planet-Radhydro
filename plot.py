import numpy as np
import matplotlib.pyplot as plt

t_sec, M_env_g = np.loadtxt("envelope_mass.dat", unpack=True)

M_jup = 1.898e30        
sec_per_year = 365.25 * 24 * 3600

t_years = t_sec / sec_per_year
M_env_Mj = M_env_g / M_jup

plt.figure(figsize=(8,5))
plt.plot(t_years, M_env_Mj, c='k')

plt.xlabel("Time [years]")
plt.ylabel("Envelope Mass [M$_J$]")
plt.grid(True)

plt.tight_layout()
plt.savefig("envelopemass.png")












x = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 16]
y = [24.198299, 17.386120, 14.111127, 12.504972, 11.613775, 11.219753, 10.765821, 10.784208, 12.472906, 12.664372, 11.777444, 12.208082, 12.064149, 12.179469, 12.286561, 13.473526]
y1 = [10.398602, 9.887087, 8.314494, 7.425772, 7.173930, 7.055202, 7.038065, 7.151320, 7.522410, 8.116655, 8.249064, 8.497382, 8.504907, 8.715344, 8.801968, 9.798455]
y2 = [8.821451, 7.824036, 6.359097, 6.122839, 5.985250, 6.011836, 6.152104, 6.121643, 6.650613, 6.996904, 7.153968, 7.208009, 7.455704, 7.399303, 7.693568, 8.247563]
y3 = [8.795260, 7.566048, 6.381957, 6.008609, 5.882124, 6.013324, 6.163403, 6.175591, 6.515622, 7.002858, 7.082887, 7.191937, 7.547529, 7.557280, 7.704638, 8.345074]

plt.figure(figsize=(8,5))
plt.plot(x, y, label="-O0")
plt.plot(x, y1, label="-O1")
plt.plot(x, y2, label="-O2")
plt.plot(x, y3, label="-O3")

plt.xlabel("n threads")
plt.ylabel("Average Runtime [s]")
plt.grid(True)

plt.tight_layout()
plt.savefig("threadtiming.png")












x = np.asarray(x, dtype='float32')
y1 = np.asarray(y1, dtype='float32')
y = np.asarray(y, dtype='float32')
y3 = np.asarray(y3, dtype='float32')
y2 = np.asarray(y2, dtype='float32')

spddeup = y[0]/y
spddeup1 = y1[0]/y1
spddeup2 = y2[0]/y2
spddeup3 = y3[0]/y3

plt.figure(figsize=(8,5))
plt.plot(x, spddeup, label="-O0")
plt.plot(x, spddeup1, label="-O1")
plt.plot(x, spddeup2, label="-O2")
plt.plot(x, spddeup3, label="-O3")

plt.xlabel("n threads")
plt.ylabel("Speedup")
plt.grid(True)

plt.tight_layout()
plt.savefig("speedup.png")









effic = spddeup/x
effic1 = spddeup1/x
effic2 = spddeup2/x
effic3 = spddeup3/x

plt.figure(figsize=(8,5))
plt.plot(x, effic, label="-O0")
plt.plot(x, effic1, label="-O1")
plt.plot(x, effic2, label="-O2")
plt.plot(x, effic3, label="-O3")

plt.xlabel("n threads")
plt.ylabel("Thread Efficiency")
plt.grid(True)

plt.tight_layout()
plt.savefig("Efficiency.png")


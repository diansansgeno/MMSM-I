import numpy as np
import matplotlib.pyplot as plt

g = 9.8
v0 = 50
theta0 = np.pi / 3
#kapa = 0.01

def F(t, u):
    vx = u[2]
    vz = u[3]
    v = np.sqrt(vx**2 + vz**2)

    dxdt = vx
    dzdt = vz
    dvxdt = -g * kapa * kapa * v * vx
    dvzdt = -g - g * kapa * kapa * v * vz

    return np.array([dxdt, dzdt, dvxdt, dvzdt])

n_max = 20000
h = 0.001

t = np.zeros(n_max)
u = np.zeros((n_max, 4))

v0x = v0 * np.cos(theta0)
v0z = v0 * np.sin(theta0)

u[0, :] = np.array([0, 0, v0x, v0z])
t[0] = 0

nfinal = n_max


k_lista = [0, 0.01, 0.1]

for kapa in k_lista:
    for k in range(n_max - 1):
        t[k+1] = t[k] + h

        K1 = h * F(t[k], u[k])
        K2 = h * F(t[k] + h/2, u[k] + K1/2)
        K3 = h * F(t[k] + h/2, u[k] + K2/2)
        K4 = h * F(t[k] + h, u[k] + K3)

        u[k+1] = u[k] + (K1 + 2*K2 + 2*K3 + K4) / 6

        # opreste cand depaseste
        if u[k, 1] >= 0 and u[k+1, 1] < 0:
            nfinal = k

            # intrapolare liniara
            z1 = u[k, 1]
            z2 = u[k+1, 1]
            alpha = z1 / (z1 - z2)

            x_impact = u[k, 0] + alpha * (u[k+1, 0] - u[k, 0])
            t_impact = t[k] + alpha * (t[k+1] - t[k])

            break

    x = u[:nfinal+1, 0]
    z = u[:nfinal+1, 1]
    t = t[:nfinal+1]

    # Add impact point
    x = np.append(x, x_impact)
    z = np.append(z, 0)
    t = np.append(t, t_impact)

    i_max = np.argmax(z)
    x_max = x[i_max]
    z_max = z[i_max]
    t_max = t[i_max]

    print("Index final:", nfinal)
    print("Inaltime maxima:", z_max)
    print("Timp pana la inaltime maxima:", t_max)
    print("Timp total de zbor:", t_impact)
    print("Bataia (distanta):", x_impact)

    plt.figure(1)

    plt.plot(x, z, label="Traiectorie")

    # Max height
    plt.scatter(x_max, z_max, color="red", label="Inaltime maxima")
    plt.text(x_max, z_max,
             f"H max = {z_max:.2f}",
             fontsize=10,
             verticalalignment="bottom")

    # Impact
    plt.scatter(x_impact, 0, color="black", label="Impact")
    plt.text(x_impact, 0,
             f"x_max = {x_impact:.2f}",
             fontsize=10,
             verticalalignment="bottom")

    plt.xlabel("x (m)")
    plt.ylabel("z (m)")
    plt.title("Traiectorie proiectil cu rezistenta aerului")
    plt.legend()
    plt.grid()

    
# -*- coding: utf-8 -*-
"""
Laborator 3 - Mișcarea unui punct într-un mediu rezistent
Metoda: Coordonate hodografice (v, θ) cu RK4 și metoda trapezului
Animație în stilul exemplului din laborator

Autor: [Numele tău]
Data: Aprilie 2026
"""

import numpy as np
import matplotlib.pyplot as plt


g = 9.81                      
k = 0.05                     

# Condiții inițiale
v0 = 50.0                     # viteza inițială [m/s]
theta0 = np.pi / 3            # unghi inițial (60°)
x0 = 0.0                      # poziția inițială x [m]
z0 = 0.0                      # poziția inițială z [m] (lansare de la sol)

# Parametri numerici
h = 0.01                      # pasul de timp [s]
t_max = 15.0                  # timp maxim de simulare [s]
n_max = int(t_max / h)

eps = 1e-8                    # toleranță

# ============================================================================
# Sistemul în coordonate hodografice (13)
# ============================================================================

def dv_dt(v, theta):
    """dv/dt = -g*k*v - g*sin(theta)"""
    return -g * k * v - g * np.sin(theta)

def dtheta_dt(v, theta):
    """dθ/dt = -g*cos(theta)/v"""
    if v < eps:
        return 0.0
    return -g * np.cos(theta) / v

def rk4_hodograph(v, theta, h):
    """Un pas RK4 pentru sistemul (v, θ)"""
    # k1
    k1_v = h * dv_dt(v, theta)
    k1_theta = h * dtheta_dt(v, theta)
    
    # k2
    v_mid = v + k1_v/2
    theta_mid = theta + k1_theta/2
    k2_v = h * dv_dt(v_mid, theta_mid)
    k2_theta = h * dtheta_dt(v_mid, theta_mid)
    
    # k3
    v_mid = v + k2_v/2
    theta_mid = theta + k2_theta/2
    k3_v = h * dv_dt(v_mid, theta_mid)
    k3_theta = h * dtheta_dt(v_mid, theta_mid)
    
    # k4
    v_next_pred = v + k3_v
    theta_next_pred = theta + k3_theta
    k4_v = h * dv_dt(v_next_pred, theta_next_pred)
    k4_theta = h * dtheta_dt(v_next_pred, theta_next_pred)
    
    # Combinare
    v_next = v + (k1_v + 2*k2_v + 2*k3_v + k4_v) / 6
    theta_next = theta + (k1_theta + 2*k2_theta + 2*k3_theta + k4_theta) / 6
    
    return v_next, theta_next

def trapezoidal_position(x, z, v, theta, v_next, theta_next, h):
    """Metoda trapezului pentru integrarea poziției (14)"""
    x_next = x + (h/2) * (v * np.cos(theta) + v_next * np.cos(theta_next))
    z_next = z + (h/2) * (v * np.sin(theta) + v_next * np.sin(theta_next))
    return x_next, z_next

# ============================================================================
# Simularea principală
# ============================================================================

# Inițializare vectori
t = np.zeros(n_max)
v = np.zeros(n_max)
theta = np.zeros(n_max)
x = np.zeros(n_max)
z = np.zeros(n_max)

# Condiții inițiale
t[0] = 0.0
v[0] = v0
theta[0] = theta0
x[0] = x0
z[0] = z0

nfinal = n_max
x_impact = 0.0
t_impact = 0.0

print("=" * 60)
print("SIMULAREA MIȘCĂRII ÎN MEDIU REZISTENT")
print("=" * 60)
print(f"v0 = {v0} m/s, θ0 = {np.degrees(theta0):.1f}°")
print(f"k = {k}, g = {g} m/s²")
print(f"Pas de timp: h = {h} s")
print("-" * 60)

# Bucla de integrare
for n in range(n_max - 1):
    # Pasul 1: RK4 pentru (v, θ)
    v_next, theta_next = rk4_hodograph(v[n], theta[n], h)
    
    # Pasul 2: Metoda trapezului pentru (x, z)
    x_next, z_next = trapezoidal_position(x[n], z[n], v[n], theta[n], 
                                           v_next, theta_next, h)
    
    # Salvare
    t[n+1] = t[n] + h
    v[n+1] = v_next
    theta[n+1] = theta_next
    x[n+1] = x_next
    z[n+1] = z_next
    
    # Verificare impact cu solul
    if z[n] >= 0 and z[n+1] < 0:
        nfinal = n
        # Interpolare liniară pentru punctul de impact
        alpha = z[n] / (z[n] - z[n+1])
        x_impact = x[n] + alpha * (x[n+1] - x[n])
        t_impact = t[n] + alpha * (t[n+1] - t[n])
        break

# Trunchiere vectori
t = t[:nfinal+1]
v = v[:nfinal+1]
theta = theta[:nfinal+1]
x = x[:nfinal+1]
z = z[:nfinal+1]

# Adăugare punct de impact
x = np.append(x, x_impact)
z = np.append(z, 0.0)
t = np.append(t, t_impact)
v = np.append(v, v[-1])
theta = np.append(theta, theta[-1])

# Găsirea înălțimii maxime
i_max = np.argmax(z[:-1])
x_max = x[i_max]
z_max = z[i_max]
t_max_flight = t[i_max]

print(f"Înălțime maximă: {z_max:.2f} m la t = {t_max_flight:.2f} s")
print(f"Timp total de zbor: {t_impact:.2f} s")
print(f"Bătaia (distanța pe orizontală): {x_impact:.2f} m")
print(f"Viteza la impact: {v[-2]:.2f} m/s")
print(f"Unghi la impact: {np.degrees(theta[-2]):.1f}°")
print("=" * 60)

# ============================================================================
# ANIMAȚIA - STILUL EXACT DIN EXEMPLU
# ============================================================================

def animate_motion(x, z, t, v, theta, x_impact, z_max, x_max, t_max_flight):
    """
    Animația mișcării folosind același stil ca în exemplu
    cu plt.cla(), plt.pause(), etc.
    """
    plt.figure(figsize=(12, 8))
    
    # Calculăm limitele pentru axe
    x_min = -5
    x_max_plot = max(x) + 10
    z_min = -2
    z_max_plot = max(z) + 5
    
    for i in range(len(t)):
        # Șterge conținutul curent
        plt.cla()
        
        # Desenează punctul curent (punct material)
        plt.plot(x[i], z[i], 'ro', markersize=10, label='Punct material')
        
        # Desenează vectorul viteză (săgeată)
        # Calculăm componentele vitezei
        vx_i = v[i] * np.cos(theta[i])
        vz_i = v[i] * np.sin(theta[i])
        # Normalizăm pentru vizualizare (factor de scalare)
        scale = 0.5
        plt.arrow(x[i], z[i], scale * vx_i, scale * vz_i, 
                  head_width=2, head_length=3, fc='orange', ec='orange', 
                  alpha=0.8, label='Viteză')
        
        # Desenează traiectoria parcursă până acum
        plt.plot(x[:i+1], z[:i+1], 'b-', linewidth=2, label='Traiectorie')
        
        # Desenează punctul de înălțime maximă (când ajungem la el)
        if i >= i_max:
            plt.plot(x_max, z_max, 'gs', markersize=10, label='Înălțime maximă')
        
        # Desenează punctul de impact (când ajungem la el)
        if i >= nfinal:
            plt.plot(x_impact, 0, 'ks', markersize=10, label='Impact')
        
        # Setează limitele axelor
        plt.xlim(x_min, x_max_plot)
        plt.ylim(z_min, z_max_plot)
        
        # Linii de referință
        plt.axhline(y=0, color='black', linewidth=2, alpha=0.5)
        plt.axvline(x=0, color='black', linewidth=1, alpha=0.3)
        
        # Axe egale pentru a păstra proporțiile
        plt.axis('equal')
        
        # Grid și etichete
        plt.grid(True, alpha=0.3)
        plt.xlabel("x (m)", fontsize=12)
        plt.ylabel("z (m)", fontsize=12)
        
        # Titlu cu informații
        plt.title(f"Mișcare în mediu rezistent | t={t[i]:.2f} s | v={v[i]:.2f} m/s | θ={np.degrees(theta[i]):.1f}°", 
                  fontsize=14)
        
        # Legendă
        plt.legend(loc='upper right')
        
        # Pauză pentru animație
        plt.pause(0.02)
    
    plt.show()

# ============================================================================
# ANIMAȚIA CU PUNCT ȘI TRAIECTORIE (STILUL EXACT DIN EXEMPLU)
# ============================================================================

def animate_simple(x, z, t, v, theta):
    """
    Animație simplă în stilul exact din exemplu:
    - Un punct pentru poziția curentă
    - Linie pentru traiectorie
    - Text cu informații
    """
    plt.figure(figsize=(12, 8))
    
    # Calculăm limitele
    x_min = -5
    x_max = max(x) + 10
    z_min = -2
    z_max = max(z) + 5
    
    for i in range(len(t)):
        # Șterge figura
        plt.cla()
        
        # Desenează punctul curent
        plt.plot(x[i], z[i], 'ro', markersize=12, label='Punct material')
        
        # Desenează traiectoria până acum
        plt.plot(x[:i+1], z[:i+1], 'b-', linewidth=2, label='Traiectorie')
        
        # Desenează vectorul viteză
        vx_i = v[i] * np.cos(theta[i])
        vz_i = v[i] * np.sin(theta[i])
        scale = 0.3  # factor de scalare pentru vizualizare
        plt.arrow(x[i], z[i], scale * vx_i, scale * vz_i,
                  head_width=1.5, head_length=2, fc='orange', ec='orange',
                  alpha=0.8, label='Viteză')
        
        # Setează limitele
        plt.xlim(x_min, x_max)
        plt.ylim(z_min, z_max)
        
        # Linii de referință
        plt.axhline(y=0, color='k', linewidth=2)
        plt.axvline(x=0, color='k', linewidth=1, alpha=0.5)
        
        # Etichete
        plt.xlabel("x (m)", fontsize=12)
        plt.ylabel("z (m)", fontsize=12)
        plt.title(f"Simulare mișcare | t={t[i]:.2f} s | v={v[i]:.2f} m/s | θ={np.degrees(theta[i]):.1f}°", 
                  fontsize=14)
        
        # Setează axele egale
        plt.axis('equal')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='upper right')
        
        # Pauză
        plt.pause(0.02)
    
    plt.show()

# ============================================================================
# ANIMAȚIE COMPARATIVĂ (CA ÎN EXEMPLU, CU MAI MULTE ELEMENTE)
# ============================================================================

def animate_comparative(x, z, t, v, theta, x_impact, x_max, z_max, t_max_flight, nfinal, i_max):
    """
    Animație comparativă similară cu exemplul care arată:
    - Punctul curent
    - Traiectoria
    - Puncte speciale (max height, impact)
    - Informații despre distanță
    """
    plt.figure(figsize=(14, 10))
    
    # Calculăm limitele
    x_min = -5
    x_max_plot = max(x) + 10
    z_min = -2
    z_max_plot = max(z) + 5
    
    # Calculăm bătaia (distanța totală pe orizontală)
    range_total = x_impact
    
    for i in range(len(t)):
        # Șterge conținutul curent
        plt.cla()
        
        # ==========================================
        # Desenează elementele principale
        # ==========================================
        
        # Punctul curent
        plt.plot(x[i], z[i], 'ro', markersize=12, label='Punct material')
        
        # Traiectoria parcursă
        plt.plot(x[:i+1], z[:i+1], 'b-', linewidth=2, label='Traiectorie')
        
        # Vectorul viteză
        vx_i = v[i] * np.cos(theta[i])
        vz_i = v[i] * np.sin(theta[i])
        scale = 0.3
        plt.arrow(x[i], z[i], scale * vx_i, scale * vz_i,
                  head_width=1.5, head_length=2, fc='orange', ec='orange',
                  alpha=0.8, label='Vector viteză')
        
        # ==========================================
        # Puncte speciale (când ajungem la ele)
        # ==========================================
        
        # Punctul de înălțime maximă
        if i >= i_max:
            plt.plot(x_max, z_max, 'gs', markersize=12, label='Înălțime maximă')
            # Adaugă text
            plt.text(x_max, z_max + 2, f'H_max = {z_max:.1f} m', 
                     fontsize=10, ha='center', bbox=dict(boxstyle='round', facecolor='wheat'))
        
        # Punctul de impact
        if i >= nfinal:
            plt.plot(x_impact, 0, 'ks', markersize=12, label='Impact')
            # Adaugă text
            plt.text(x_impact, -3, f'R = {range_total:.1f} m', 
                     fontsize=10, ha='center', bbox=dict(boxstyle='round', facecolor='wheat'))
        
        # ==========================================
        # Configurare axe și aspect
        # ==========================================
        
        plt.xlim(x_min, x_max_plot)
        plt.ylim(z_min, z_max_plot)
        
        # Linii de referință
        plt.axhline(y=0, color='black', linewidth=2, alpha=0.5)
        plt.axvline(x=0, color='black', linewidth=1, alpha=0.3)
        
        # Axe egale
        plt.axis('equal')
        
        # Grid
        plt.grid(True, alpha=0.3)
        
        # Etichete
        plt.xlabel("x (m)", fontsize=12)
        plt.ylabel("z (m)", fontsize=12)
        
        # Titlu cu informații
        plt.title(f"Simulare mișcare în mediu rezistent | t={t[i]:.2f} s | "
                  f"v={v[i]:.2f} m/s | θ={np.degrees(theta[i]):.1f}° | "
                  f"k={k}", fontsize=14)
        
        # Legendă
        plt.legend(loc='upper right', fontsize=10)
        
        # Pauză pentru animație
        plt.pause(0.02)
    
    plt.show()

# ============================================================================
# RULEAZĂ ANIMAȚIILE
# ============================================================================

print("\n" + "=" * 60)
print("Pornire animație...")
print("=" * 60)

# Alege ce animație vrei să rulezi:

# 1. Animație simplă (stilul exact din exemplu)
print("\n1. Animație simplă (punct + traiectorie)...")
animate_simple(x, z, t, v, theta)

# 2. Animație completă cu puncte speciale
print("\n2. Animație completă (cu înălțime maximă și impact)...")
animate_comparative(x, z, t, v, theta, x_impact, x_max, z_max, t_max_flight, nfinal, i_max)

# 3. Animație cu vector viteză
print("\n3. Animație cu vector viteză...")
animate_motion(x, z, t, v, theta, x_impact, z_max, x_max, t_max_flight)

print("\n" + "=" * 60)
print("ANIMAȚIE FINALIZATĂ!")
print("=" * 60)

# ============================================================================
# Grafic static suplimentar (opțional)
# ============================================================================

# Pentru a vedea toate detaliile static, afișăm și un grafic final
plt.figure(figsize=(12, 8))
plt.plot(x, z, 'b-', linewidth=2, label='Traiectorie')
plt.plot(x[0], z[0], 'ro', markersize=10, label='Start')
plt.plot(x_max, z_max, 'gs', markersize=12, label=f'Înălțime maximă: {z_max:.1f} m')
plt.plot(x_impact, 0, 'ks', markersize=12, label=f'Impact: x = {x_impact:.1f} m')
plt.xlabel("x (m)", fontsize=12)
plt.ylabel("z (m)", fontsize=12)
plt.title(f"Traiectoria finală - k = {k}", fontsize=14)
plt.grid(True, alpha=0.3)
plt.axhline(y=0, color='black', linewidth=2)
plt.axis('equal')
plt.legend(loc='upper right')
plt.show()

# ============================================================================
# Afișare rezultate finale
# ============================================================================

print("\n" + "=" * 60)
print("REZULTATE FINALE")
print("=" * 60)
print(f"k = {k}")
print(f"Unghi inițial: {np.degrees(theta0):.1f}°")
print(f"Viteză inițială: {v0} m/s")
print(f"Înălțime maximă: {z_max:.2f} m (la x = {x_max:.2f} m, t = {t_max_flight:.2f} s)")
print(f"Bătaie: {x_impact:.2f} m")
print(f"Timp total de zbor: {t_impact:.2f} s")
print(f"Viteză la impact: {v[-2]:.2f} m/s")
print(f"Unghi la impact: {np.degrees(theta[-2]):.1f}°")
print("=" * 60)
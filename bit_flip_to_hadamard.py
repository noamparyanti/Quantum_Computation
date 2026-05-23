import numpy as np
import matplotlib.pyplot as plt
from Box import Box
from Harmonic_Osilator import Harmonic_Osilator

# --- קונפיגורציה ---
L_VAL = 1.0
N_BASIS = 150
NUM_X = 4000
Ti = 400
OMEGA_LOCK = 1500.0  # תדר גבוה מאוד ללכידה חדה
X_GLOBAL = np.linspace(0, 1, NUM_X)

POS_0 = 0.25
POS_1 = 0.75


def run_qubit_circuit_v3():
    # 1. הגדרת מערכות
    box = Box(N=N_BASIS, xmin=0.0, xmax=1.0, num=NUM_X)
    box.x = X_GLOBAL

    ho_left = Harmonic_Osilator(N=N_BASIS, m=1.0, omega=OMEGA_LOCK, hbar=1.0, x_center=POS_0, num=NUM_X)
    ho_left.x = X_GLOBAL
    ho_right = Harmonic_Osilator(N=N_BASIS, m=1.0, omega=OMEGA_LOCK, hbar=1.0, x_center=POS_1, num=NUM_X)
    ho_right.x = X_GLOBAL

    # 2. זמנים
    E1 = (np.pi ** 2 * 1.0 ** 2) / (2.0 * 1.0 * L_VAL ** 2)
    T_X = 0.5*(np.pi * 1.0) / (4.0 * E1)
    T_H = 2 * T_X
    T_HOLD = T_X

    # 3. חישוב השלבים

    # --- שלב 1: Bit-Flip (X Gate) ---
    c1_0 = box.overlaps_with_state(lambda x: ho_left.phi[0](x))
    t1 = np.linspace(0, T_X, Ti)
    prob1 = np.abs(box.evolve_coeffs(c1_0, t1) @ np.stack([box.phi[i](X_GLOBAL) for i in range(N_BASIS)])) ** 2

    # --- שלב 2: Hold |1> ---
    psi1_end = box.psi_from_coeffs(box.evolve_coeffs(c1_0, T_X))
    c2_0 = ho_right.overlaps_with_state(lambda x: psi1_end)
    t2 = np.linspace(0, T_HOLD, Ti)
    prob2 = np.abs(
        ho_right.evolve_coeffs(c2_0, t2) @ np.stack([ho_right.phi[i](X_GLOBAL) for i in range(N_BASIS)])) ** 2

    # --- שלב 3: Hadamard (H Gate) ---
    psi2_end = ho_right.psi_from_coeffs(ho_right.evolve_coeffs(c2_0, T_HOLD))
    c3_0 = box.overlaps_with_state(lambda x: psi2_end)
    t3 = np.linspace(0, T_H, Ti)
    prob3 = np.abs(box.evolve_coeffs(c3_0, t3) @ np.stack([box.phi[i](X_GLOBAL) for i in range(N_BASIS)])) ** 2

    # --- שלב 4: Superposition Hold (Dual Lock) ---
    psi3_end = box.psi_from_coeffs(box.evolve_coeffs(c3_0, T_H))
    c4_l = ho_left.overlaps_with_state(lambda x: psi3_end)
    c4_r = ho_right.overlaps_with_state(lambda x: psi3_end)

    t4 = np.linspace(0, T_HOLD, Ti)
    psi4_l_t = ho_left.psi_from_coeffs(ho_left.evolve_coeffs(c4_l, t4))
    psi4_r_t = ho_right.psi_from_coeffs(ho_right.evolve_coeffs(c4_r, t4))

    # מימוש הנורמליזציה המדויקת של המצב: (|1> - |0>) / sqrt(2)
    psi_final = (psi4_r_t - psi4_l_t) / np.sqrt(2.0)
    prob4 = np.abs(psi_final) ** 2

    # 4. איחוד המטריצות
    prob_full = np.vstack([prob1, prob2, prob3, prob4])
    t_full = np.concatenate([t1, t2 + T_X, t3 + T_X + T_HOLD, t4 + T_X + T_HOLD + T_H])

    # 5. יצירת הגרף
    plt.figure(figsize=(16, 8))
    plt.pcolormesh(t_full, X_GLOBAL, prob_full.T, shading='auto', cmap='magma')

    # סימוני מעבר
    switch_times = [T_X, T_X + T_HOLD, T_X + T_HOLD + T_H]
    # תוויות ב-LaTeX מוקפד
    labels = ['Bit-Flip', r'Hold $|1\rangle$', 'Hadamard', r'Hold $\frac{1}{\sqrt{2}}(|1\rangle - |0\rangle)$']

    for ts in switch_times:
        plt.axvline(x=ts, color='white', linestyle='--', alpha=0.7, linewidth=2)

    mid_points = [T_X / 2, T_X + T_HOLD / 2, T_X + T_HOLD + T_H / 2, T_X + T_HOLD + T_H + T_HOLD / 2]
    for mid, lbl in zip(mid_points, labels):
        plt.text(mid, 0.92, lbl, color='white', ha='center', fontsize=12, fontweight='bold',
                 bbox=dict(facecolor='black', alpha=0.3, edgecolor='none'))

    plt.xlabel(r"Time (T)", fontsize=14)
    plt.ylabel(r"Position (x/L)", fontsize=14)
    plt.xlim(0, t_full[-1])
    plt.ylim(0, 1)

    # הוספת ציר X בערכי יחידות זמן אטומיות/פיזיקליות אם תרצה
    plt.xticks([0, T_X, T_X + T_HOLD, T_X + T_HOLD + T_H, t_full[-1]],
               ['0', r'$T_{X} = \frac{T_0}{2\pi}$', r'$T_{h1}  = \frac{T_0}{\pi}$', r'$T_{H} = \frac{2T_0}{\pi}$', r'$T_{end} = \frac{5T_0}{2\pi}$'] , fontsize=12)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_qubit_circuit_v3()
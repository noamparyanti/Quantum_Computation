import numpy as np
import matplotlib.pyplot as plt

# --- פרמטרים ---
L = 1.0
h_bar = 1.0
mass = 1.0
r = (h_bar ** 2 * np.pi ** 2) / (2 * mass * (L) ** 2)
N_states = 40
T_H = (h_bar * np.pi/2) / r

x = np.linspace(-L/2, L/2, 1000)
dx = x[1] - x[0]

# --- 1. בניית מצב התחלתי גאוסיאני (בצד ימין) ---
x0 = 0.25 * L  # מרכז הגאוסיאן בימין
sigma = 0.1 * L  # רוחב הגאוסיאן
f0 = np.exp(-(x - x0) ** 2 / (2 * sigma ** 2))
f0 /= np.sqrt(np.sum(f0 ** 2) * dx)  # נרמול

# --- 2. בניית מצב המטרה (Ideal Hadamard) ---
# f_target = 1/sqrt(2) * (f0(x) + i*f0(-x))
f0_left = np.exp(-(x + x0) ** 2 / (2 * sigma ** 2))  # השתקפות לשמאל
f0_left /= np.sqrt(np.sum(f0_left ** 2) * dx)

psi_target = (1 / np.sqrt(2)) * (f0 + 1j * f0_left)


# --- 3. סימולציה של התפתחות בזמן בבור ---
def get_actual_psi(t):
    psi = np.zeros_like(x, dtype=complex)
    # בבור מ-L- עד L, האנרגיה היא E_n = r * n^2
    # כאשר r מחושב לפי האורך הכולל 2L
    r_actual = r
    for n in range(1, N_states + 1):
        # 1. מצבים אי-זוגיים (n = 2, 4, 6...)
        # אלו פונקציות הסינוס בבור סימטרי
        if n % 2 == 0:
            phi_n = (1 / np.sqrt(L)) * np.sin((n * np.pi * x) / (2 * L))
        # 2. מצבים זוגיים (n = 1, 3, 5...)
        # אלו פונקציות הקוסינוס בבור סימטרי
        else:
            phi_n = (1 / np.sqrt(L)) * np.cos((n * np.pi * x) / (2 * L))

        # חישוב המקדם (Overlap) של המצב ההתחלתי f0 עם המצב העצמי n
        c_n = np.sum(np.conj(phi_n) * f0) * dx

        # התפתחות בזמן: הכפלה באקספוננט האנרגיה n^2
        psi += c_n * phi_n * np.exp(-1j * (r_actual * n ** 2) * t / h_bar)

    return psi


psi_actual = get_actual_psi(T_H)
psi_actual /= np.sqrt(np.sum(np.abs(psi_actual) ** 2) * dx)

# --- 4. השוואה ויזואלית ---
plt.figure(figsize=(10, 5))
plt.plot(x, np.abs(psi_target) ** 2, 'k--', label='Target (Ideal Gaussian)', alpha=0.5)
plt.plot(x, np.abs(psi_actual) ** 2, 'r', label='Actual (Evolution at T_H)')
plt.fill_between(x, np.abs(psi_actual) ** 2, color='red', alpha=0.1)

plt.title(f"Hadamard with Gaussian Packet\nFidelity: {np.abs(np.sum(np.conj(psi_target) * psi_actual) * dx) ** 2:.4f}")
plt.xlabel("Position (x)")
plt.ylabel("$|\psi|^2$")
plt.legend()
plt.grid(True, alpha=0.2)
plt.show()
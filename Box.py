# Box.py
from __future__ import annotations
import math
import numpy as np
from typing import Optional
from matplotlib import pyplot as plt


from QSA import QSA, Array, PhiFunc


class Box(QSA):
    """
    Infinite square well (particle in a box) on [0, L]
      phi_n(x) = sqrt(2/L) sin(n*pi*x/L), n=1..N
      E_n = (pi^2 hbar^2 n^2)/(2 m L^2)
    """

    def __init__(
        self,
        N: int,
        L: float = 1.0,
        m: float = 1.0,
        hbar: float = 1.0,
        *,
        xmin: float = 0.0,
        xmax: Optional[float] = None,
        num: int = 8001,
    ):
        if N < 1:
            raise ValueError("N must be >= 1")
        if L <= 0 or m <= 0 or hbar <= 0:
            raise ValueError("L, m, hbar must be positive")

        self.L = float(L)
        self.m = float(m)

        if xmax is None:
            xmax = L
        if abs(xmin - 0.0) > 0 and xmin != 0.0:
            # allow but typical is [0,L]
            pass

        n = np.arange(1, N + 1, dtype=float)
        E = (math.pi**2 * hbar**2 * n**2) / (2.0 * m * L**2)

        def make_phi(nn: int) -> PhiFunc:
            k = nn * math.pi / L
            norm = math.sqrt(2.0 / L)

            def phi(x: Array) -> Array:
                x = np.asarray(x, dtype=float)
                out = np.zeros_like(x, dtype=float)
                mask = (x >= 0.0) & (x <= L)
                out[mask] = norm * np.sin(k * x[mask])
                return out.astype(complex)

            return phi

        phi = [make_phi(int(ni)) for ni in n]

        super().__init__(E=E, phi=phi, hbar=hbar, x=None)
        self.set_space(xmin, float(xmax), num=num)
def plot_coefficients(c0):
    """
    מציג את התפלגות המקדמים (ההסתברויות) של המצבים העצמיים.
    """
    probabilities = np.abs(c0) ** 2
    n_indices = np.arange(1, len(c0) + 1)

    plt.figure(figsize=(10, 5))

    # שימוש ב-stem plot מתאים מאוד להצגת ערכים בדידים (דיסקרטיים)
    markerline, stemlines, baseline = plt.stem(n_indices, probabilities)

    plt.setp(markerline, 'markerfacecolor', 'red')
    plt.title(r"Energy Level Occupation (Coefficients $|c_n|^2$)", fontsize=14)
    plt.xlabel("State Index (n)", fontsize=12)
    plt.ylabel("Probability $|c_n|^2$", fontsize=12)
    plt.grid(axis='y', alpha=0.3)

    # הוספת טקסט שמראה את סך ההסתברות (לוודא נרמול)
    total_prob = np.sum(probabilities)
    plt.text(0.95, 0.9, f"Total Prob: {total_prob:.4f}",
             transform=plt.gca().transAxes, ha='right', fontsize=10,
             bbox=dict(facecolor='white', alpha=0.5))

    plt.show()


def excite_first_n_states(system: QSA, n_to_excite: int = 10):
    """
    יוצרת וקטור מקדמים שמעורר את n המצבים הראשונים באופן שווה.
    """
    if n_to_excite > system.N:
        raise ValueError(f"המערכת כוללת רק {system.N} מצבים.")

    # 1. יצירת וקטור מקדמים מאופס
    c0 = np.zeros(system.N, dtype=complex)

    # 2. השמת ערך אחיד ל-n המצבים הראשונים
    # אנחנו מחלקים בשורש n כדי לשמור על נרמול (סכום ההסתברויות = 1)
    c0[:n_to_excite] = 1.0 / np.sqrt(n_to_excite)

    return c0
def rect_pulse(t, center=0, width=1):
    """
    יוצר פונקציית מלבן
    t: מערך הזמן
    center: מרכז המלבן
    width: רוחב המלבן
    """
    return np.where(np.abs(t - center) < width/2, 1, 0)

# 1. יצירת המערכת (בור פוטנציאל אינסופי)
# נשתמש ב-50 מצבים כדי לקבל ייצוג מדויק של חבילת גלים
L = 1.0
box = Box(N=50, L=L)

# 2. הגדרת פונקציית גל התחלתית (Gaussian Wavepacket)
# חבילת גלים ממוקמת ב-L/4 עם מהירות (תנע) התחלתית
x0 = L / 5
sigma = 0.1
k0 = 5.0  # תנע התחלתי

def initial_psi(x):
    # גאוסיאן כפול איבר פאזה (שנותן לו תנע)
    return rect_pulse(x,x0,sigma)

# 3. חישוב המקדמים (c_n) עבור המצב ההתחלתי
c0 = box.overlaps_with_state(initial_psi)


# 4. הגדרת ציר הזמן (מ-0 עד 10 שניות)
t = np.linspace(0, 1.5, 1000)

# 5. הרצת האנימציה המובנית
# נגדיר V_of_x כדי לצייר את גבולות הבור בצורה ויזואלית
def potential_viz(x):
    # בבור אינסופי הפוטנציאל הוא 0 בפנים, אז נחזיר פשוט 0
    return np.zeros_like(x)

anim = box.animate_probability_density(
    c0=c0,
    t=t,
    V_of_x=potential_viz,
    title="Evolution in Infinite Square Well",
    show_phase=True  # מציג גם את השינוי בפאזה למטה
)





# שימוש (בהמשך לקוד הקודם):
plot_coefficients(c0)

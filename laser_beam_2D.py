import numpy as np
import matplotlib.pyplot as plt

# קבועים פיזיקליים (SI Units)
H_BAR = 1.0545718e-34  # J*s
M_ELECTRON = 9.10938356e-31  # kg


def plot_analytic_trap(sigma_um=10, u_peak_mev=50):
    # המרה ליחידות SI
    sigma = sigma_um * 1e-6
    u_peak = u_peak_mev * 1.60218e-22  # המרה מ-meV ל-Joules (כפול 10^-3 ואז מטען אלקטרון)

    # 1. חישוב פרמטרים אנליטיים
    l = np.sqrt(2) * sigma
    u_0 = (4 / np.exp(1)) * u_peak  # עומק הבור במרכז

    # 2. חישוב תדירות הלכידה ואנרגיית מצב היסוד (אנליטית)
    omega = np.sqrt((2 * u_0) / (M_ELECTRON * sigma ** 2))
    e_g = H_BAR * omega  # האנרגיה מעל הקרקעית

    target_level = u_0 + e_g

    # 3. הכנת הרשת לשרטוט (נחזור ליחידות מיקרומטר לנוחות)
    grid_lim = 3 * sigma_um
    x = np.linspace(-grid_lim, grid_lim, 500)
    y = np.linspace(-grid_lim, grid_lim, 500)
    X, Y = np.meshgrid(x, y)

    # חישוב הפוטנציאל (ביחידות Joules)
    Z = np.zeros_like(X)
    l_um = np.sqrt(2) * sigma_um
    for i, j in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        Z += u_peak * np.exp(-((X - i * l_um) ** 2 + (Y - j * l_um) ** 2) / (2 * sigma_um ** 2))**2

    # --- שרטוט ---
    plt.figure(figsize=(10, 8))

    # מפת גובה (ב-meV לצורך הקריאות)
    Z_mev = Z / 1.60218e-22
    contour_bg = plt.contourf(X, Y, Z_mev, 100, cmap='magma')
    plt.colorbar(contour_bg, label='Potential Energy [meV]')

    # המסיכה עבור הקונטור (כדי להוריד עקומות חיצוניות)
    R_mask = 1.2 * sigma_um
    Z_masked = Z_mev.copy()
    Z_masked[(X ** 2 + Y ** 2) > R_mask ** 2] = np.nan

    # ציור רמת היסוד האנליטית
    target_level_mev = target_level / 1.60218e-22
    cs = plt.contour(X, Y, Z_masked, levels=[target_level_mev], colors='cyan', linewidths=2.5)

    # כיתוב עם הערך האמיתי ב-micro-eV
    eg_uev = (e_g / 1.60218e-25)
    plt.clabel(cs, inline=True, fmt={target_level_mev: f'Eg: {eg_uev:.2f} ueV'}, fontsize=10)

    plt.title(
        f"Analytic Trap: $\sigma={sigma_um}\mu m$, $U_{{peak}}={u_peak_mev}meV$\nGround State calculated as $H_{{bar}}\Omega$")
    plt.xlabel("x [$\mu m$]")
    plt.ylabel("y [$\mu m$]")
    plt.axis('equal')
    plt.show()


# הרצה עם ערכים ריאליים
plot_analytic_trap(sigma_um=10, u_peak_mev=50)
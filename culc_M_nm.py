import numpy as np
from scipy.integrate import quad

# פרמטרים
L = 1.0
size = 5

def alpha(x, n):
    # n=1,2,3... (סינוסים - אי-זוגי)
    return (1/np.sqrt(L)) * np.sin((n * np.pi * x) / L)

def beta(x, m):
    # m=0,1,2... (קוסינוסים - זוגי)
    return (1/np.sqrt(L)) * np.cos(((m + 0.5) * np.pi * x) / L)

# חישוב M
M = np.zeros((size, size))
for n_idx in range(size):
    n = n_idx + 1 # המצבים האי-זוגיים מתחילים מ-1
    for m in range(size):
        val, _ = quad(lambda x: alpha(x, n) * beta(x, m), 0, L)
        M[n_idx, m] = val

# חישוב מטריצת הסתברויות (אינטראקציה על חצי מישור דורשת פקטור 4 לנרמול ל-1)
# כי M_nm מחושב על חצי תחום והמצבים נפרסים רק שם
P = (2 * M)**2

print("מטריצת הסתברויות P_nm (מעוגלת):")
print("---------------------------------")
header = "      " + " ".join([f"Even_{m:<5}" for m in range(size)])
print(header)

for n_idx in range(size):
    row_str = f"Odd_{n_idx+1:<2} | "
    for m_idx in range(size):
        row_str += f"{P[n_idx, m_idx]:.3f}      "
    print(row_str)

print("\nמקרא:")
print("* שורות (Odd_n): המצב האנרגטי ה-n של הבסיס האנטי-סימטרי (אלפא).")
print("* עמודות (Even_m): המצב האנרגטי ה-m של הבסיס הסימטרי (בטא).")
print("* כל תא מייצג את מידת ה'חפיפה' (Overlap) בין המצבים על פני חצי המישור הימני.")
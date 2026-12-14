import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('/Users/akashsharma/Documents/Study/ML_Concepts/classification_algo/Titanic-Dataset.csv')

# Colorblind-safe pair: blue = survived, orange = did not survive
SURVIVED, DIED = '#2a6fdb', '#e8833a'

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Panel 1: survival rate by class and sex
rate = df.groupby(['Pclass', 'Sex'])['Survived'].mean().unstack()
x = np.arange(len(rate.index))
w = 0.38
ax1.bar(x - w / 2, rate['female'], w - 0.04, label='Female', color=SURVIVED)
ax1.bar(x + w / 2, rate['male'], w - 0.04, label='Male', color=DIED)
ax1.set_xticks(x)
ax1.set_xticklabels([f'Class {c}' for c in rate.index])
ax1.set_ylabel('Survival rate')
ax1.set_ylim(0, 1)
ax1.set_title('Survival rate by class and sex')
ax1.legend(frameon=False)

# Panel 2: 2D projection of the features the SVM uses
data = df.copy()
data['Sex'] = (data['Sex'] == 'male').astype(int)
X = StandardScaler().fit_transform(data[['Pclass', 'Sex', 'SibSp', 'Parch']])
proj = PCA(n_components=2).fit_transform(X)
rng = np.random.default_rng(0)
proj = proj + rng.normal(0, 0.05, proj.shape)  # jitter so overlapping points are visible
for label, color, name in [(0, DIED, 'Did not survive'), (1, SURVIVED, 'Survived')]:
    m = data['Survived'] == label
    ax2.scatter(proj[m, 0], proj[m, 1], s=18, alpha=0.5, color=color,
                edgecolors='none', label=name)
ax2.set_xlabel('PC 1')
ax2.set_ylabel('PC 2')
ax2.set_title('Features projected to 2D (PCA)')
ax2.legend(frameon=False)

for ax in (ax1, ax2):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()

# EX-04-Fit-the-ARMA-model-for-any-data-set
# AIM:
To implement ARMA model in python.

# ALGORITHM:
1. Import necessary libraries.
2. Set up matplotlib settings for figure size.
3. Define an ARMA(1,1) process with coefficients ar1 and ma1, and generate a sample of 1000 data points using the ArmaProcess class. Plot the generated time series and set the title and x- axis limits.
4. Display the autocorrelation and partial autocorrelation plots for the ARMA(1,1) process using plot_acf and plot_pacf.
5. Define an ARMA(2,2) process with coefficients ar2 and ma2, and generate a sample of 10000 data points using the ArmaProcess class. Plot the generated time series and set the title and x- axis limits.
6. Display the autocorrelation and partial autocorrelation plots for the ARMA(2,2) process using plot_acf and plot_pacf.

# PROGRAM:
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Load Dataset
data = pd.read_csv('/content/marketing_data.csv')

# Select numeric column
X = data['MntWines'].dropna()

# Number of simulated samples
N = 1000

# Figure size
plt.rcParams['figure.figsize'] = (12,6)

# -----------------------------
# Original Data
# -----------------------------
plt.plot(X)
plt.title('Original Marketing Data (MntWines)')
plt.xlabel('Observation')
plt.ylabel('Wine Spending')
plt.show()

# Original ACF & PACF
plt.subplot(2,1,1)
plot_acf(X, lags=min(30, len(X)//4), ax=plt.gca())
plt.title('Original Data ACF')

plt.subplot(2,1,2)
plot_pacf(X, lags=min(30, len(X)//4), ax=plt.gca(), method='ywm')
plt.title('Original Data PACF')

plt.tight_layout()
plt.show()

# -----------------------------
# ARMA(1,1)
# -----------------------------
arma11_model = ARIMA(X, order=(1,0,1)).fit()

phi1 = arma11_model.params['ar.L1']
theta1 = arma11_model.params['ma.L1']

ar1 = np.array([1, -phi1])
ma1 = np.array([1, theta1])

ARMA_11 = ArmaProcess(ar1, ma1).generate_sample(nsample=N)

plt.figure(figsize=(12,6))
plt.plot(ARMA_11)
plt.title('Simulated ARMA(1,1) Process')
plt.xlim([0,500])
plt.show()

plot_acf(ARMA_11)
plt.title("ACF of ARMA(1,1)")
plt.show()

plot_pacf(ARMA_11, method='ywm')
plt.title("PACF of ARMA(1,1)")
plt.show()

# -----------------------------
# ARMA(2,2)
# -----------------------------
arma22_model = ARIMA(X, order=(2,0,2)).fit()

phi1 = arma22_model.params['ar.L1']
phi2 = arma22_model.params['ar.L2']

theta1 = arma22_model.params['ma.L1']
theta2 = arma22_model.params['ma.L2']

ar2 = np.array([1, -phi1, -phi2])
ma2 = np.array([1, theta1, theta2])

ARMA_22 = ArmaProcess(ar2, ma2).generate_sample(nsample=N*10)

plt.figure(figsize=(12,6))
plt.plot(ARMA_22)
plt.title('Simulated ARMA(2,2) Process')
plt.xlim([0,500])
plt.show()

plot_acf(ARMA_22)
plt.title("ACF of ARMA(2,2)")
plt.show()

plot_pacf(ARMA_22, method='ywm')
plt.title("PACF of ARMA(2,2)")
plt.show()
```
# OUTPUT: 
<img width="1014" height="547" alt="time04-01" src="https://github.com/user-attachments/assets/cc6c91cf-026b-41e7-b9d4-885d53fc482b" />
<img width="1198" height="590" alt="time04-02" src="https://github.com/user-attachments/assets/35536a06-348d-4b5e-adf2-7d1b83939e52" />


SIMULATED ARMA(1,1) PROCESS:
<img width="993" height="528" alt="time04-03" src="https://github.com/user-attachments/assets/8b5f5184-3038-409f-933b-c0eb8b3b1273" />


Partial Autocorrelation
<img width="1002" height="528" alt="time04-05" src="https://github.com/user-attachments/assets/7ed6466d-d597-41d5-90b3-09812f158c2a" />

Autocorrelation
<img width="1002" height="528" alt="time04-04" src="https://github.com/user-attachments/assets/b0d4d1d4-2fa7-46ac-8778-0ea6bc44991b" />

SIMULATED ARMA(2,2) PROCESS:
<img width="993" height="528" alt="time04-06" src="https://github.com/user-attachments/assets/a8f90d5d-a446-4224-bc72-f39ccdd8d902" />

Partial Autocorrelation
<img width="1002" height="528" alt="time04-08" src="https://github.com/user-attachments/assets/3ff3549f-650d-488c-a427-8636b74b5aaf" />

Autocorrelation
<img width="1002" height="528" alt="time04-07" src="https://github.com/user-attachments/assets/a41f1c0b-4f6a-44a0-a24b-63760ddaae1f" />

# RESULT: 
Thus, a python program is created to fir ARMA Model successfully.

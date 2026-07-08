import pandas as pd
import os, json
import math
import matplotlib.pyplot as plt

def load_thetas():
    if not os.path.exists('thetas.json'):
        return 0.0, 0.0
    try:
        with open('thetas.json', 'r') as f:
            data = json.load(f)
        return data['theta0'], data['theta1']
    except:
        return 0.0, 0.0

def save_thetas(theta0_real, theta1_real):
    with open('thetas.json', 'w') as f:
        json.dump({'theta0': theta0_real, 'theta1': theta1_real}, f)
    print(f"Training complete. theta0={theta0_real:.4f}, theta1={theta1_real:.4f}")

def plot_data_points(df, theta0, theta1):
    plt.scatter(df['km'], df['price'], color='blue', label='Data points')
    plt.xlabel('Mileage (km)')
    plt.ylabel('Price')
    plt.title('Car Price vs Mileage')

    x = [df['km'].min(), df['km'].max()]
    y = [theta0 + theta1 * xi for xi in x]
    plt.plot(x, y, color='red', label='Regression line')

    plt.legend()
    plt.show()

def evaluate(price, predictions):
    m = len(price)
    mse = (1/m) * ((predictions - price) ** 2).sum()
    rmse = math.sqrt(mse)
    ss_res = ((price - predictions) ** 2).sum()
    ss_tot = ((price - price.mean()) ** 2).sum()
    r_squared = 1 - (ss_res / ss_tot)

    print(f"MSE:  {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r_squared:.4f}")

def train(mileage, price, learning_rate, epochs):
    m = len(mileage)

    mileage_mean = mileage.mean()
    mileage_std = mileage.std()
    mileage_norm = (mileage - mileage_mean) / mileage_std

    theta0 = 0.0
    theta1 = 0.0

    for i in range(epochs):
        predictions = theta0 + theta1 * mileage_norm
        errors = predictions - price

        tmp_theta0 = learning_rate * (1/m) * errors.sum()
        tmp_theta1 = learning_rate * (1/m) * (errors * mileage_norm).sum()

        theta0 = theta0 - tmp_theta0
        theta1 = theta1 - tmp_theta1

    # denormalize
    theta1_real = theta1 / mileage_std
    theta0_real = theta0 - theta1_real * mileage_mean

    return theta0_real, theta1_real

def main():
    ds = pd.read_csv('data.csv')
    mileage = ds['km'].values
    price = ds['price'].values

    theta0, theta1 = train(mileage, price, learning_rate=0.01, epochs=1000)

    save_thetas(theta0, theta1)

    # evaluate using real scale predictions
    predictions = theta0 + theta1 * mileage
    evaluate(price, predictions)

    plot_data_points(ds, theta0, theta1)

if __name__ == '__main__':
    main()
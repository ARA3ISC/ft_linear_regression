import sys
import json
import os

def load_thetas():
    if not os.path.exists('thetas.json'):
        return 0.0, 0.0
    try:
        with open('thetas.json', 'r') as f:
            data = json.load(f)
        return data['theta0'], data['theta1']
    except:
        return 0.0, 0.0



def estimatePrice(mileage):
    theta0, theta1 = load_thetas()
    predicted = theta0 + (theta1 * mileage)
    return predicted

if __name__ == '__main__':
    try:
        response = input('Please provide the mileage: ')
        predicted = estimatePrice(int(response))
        print(predicted)

    except ValueError as e:
        print('\nError: ',e)
        sys.exit(1)

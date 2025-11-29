import numpy as np

class CurveFitting:
    def __init__(self, coefficients, degree):
        self.degree = degree
        self.coefficients = np.load(coefficients)

    def forward(self, pv: np.ndarray, dt: np.ndarray):
        """
            pv: (x, 12) ndarray
            dt: (x, 3) ndarray, containing month, hour, and minute
        """
        start_times = dt[:, 1] * 12 + (dt[:, 2] / 5) # Convert times to 5 hour increment
        months = dt[:, 0]

        pvs = np.zeros((start_times.shape[0], 48))
        for i in range(start_times.shape[0]):
            start_time = start_times[i]
            month = months[i]

            prediction_times = np.arange(start_time, start_time + 48, 1)
            # Create the polynomial matrix bases
            for i in range(2, self.degree + 1):
                power = np.power(prediction_times, i)
                prediction_times = np.append(prediction_times, power, axis=-1)
            prediction_times = np.append(np.ones((prediction_times.shape[0], 1)), prediction_times, axis=1)
            assert prediction_times.shape == (48, self.degree + 1)
            
            # Predict PV
            pvs[i] = np.matmul(prediction_times, self.coefficients[month])
        
        return pvs


    

        
        
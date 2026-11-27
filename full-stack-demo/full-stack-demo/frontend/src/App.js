import React, { useState } from 'react';
import axios from 'axios';
import { Line } from 'react-chartjs-2';
import { Chart as ChartJS, CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend } from 'chart.js';
import { 
  Container, 
  Typography, 
  TextField, 
  Button, 
  Paper, 
  Grid,
  Box,
  CircularProgress
} from '@mui/material';
import { ThemeProvider, createTheme } from '@mui/material/styles';
import { useCallback } from 'react';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend);

const theme = createTheme({
  palette: {
    primary: {
      main: '#1976d2',
    },
    secondary: {
      main: '#dc004e',
    },
  },
});

const useErrorLog = () => {
  return useCallback((error, info) => {
    console.error("Error occurred:", error, info);
    // Here you could send error logs to a service like Sentry
  }, []);
};

export default function App() {
  const errorLog = useErrorLog();
  const [squareFootage, setSquareFootage] = useState('');
  const [bedrooms, setBedrooms] = useState('');
  const [predictedPrice, setPredictedPrice] = useState(null);
  const [error, setError] = useState('');
  const [chartData, setChartData] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setPredictedPrice(null);
    setLoading(true);

    try {
      const response = await axios.get(`http://localhost:8000/predict/${squareFootage}/${bedrooms}`);
      setPredictedPrice(response.data.predicted_price);
      
      // Prepare data for the chart
      const squareFootages = [1000, 1500, 2000, 2500, 3000];
      const predictions = await Promise.all(
        squareFootages.map(sf => 
          axios.get(`http://localhost:8000/predict/${sf}/${bedrooms}`)
            .then(res => res.data.predicted_price)
        )
      );

      const newChartData = {
        labels: squareFootages,
        datasets: [
          {
            label: 'Predicted Prices',
            data: predictions,
            borderColor: 'rgb(75, 192, 192)',
            backgroundColor: 'rgba(75, 192, 192, 0.5)',
            tension: 0.1
          },
          {
            label: 'Your Prediction',
            data: [{x: parseInt(squareFootage), y: response.data.predicted_price}],
            borderColor: 'rgb(255, 99, 132)',
            backgroundColor: 'rgba(255, 99, 132, 0.5)',
            pointRadius: 8,
            pointHoverRadius: 12,
            showLine: false
          }
        ]
      };
      setChartData(newChartData);
    } catch (err) {
      setError('Error predicting price. Please try again.');
      errorLog(err, 'Error predicting price');
      // console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <ErrorBoundary>
      <ThemeProvider theme={theme}>
        <Container maxWidth="md">
          <Box sx={{ my: 4 }}>
            <Typography variant="h3" component="h1" gutterBottom>
              House Price Predictor
            </Typography>
            <Paper elevation={3} sx={{ p: 3, mb: 3 }}>
              <form onSubmit={handleSubmit}>
                <Grid container spacing={2}>
                  <Grid item xs={12} sm={6}>
                    <TextField
                      fullWidth
                      type="number"
                      label="Square Footage"
                      variant="outlined"
                      value={squareFootage}
                      onChange={(e) => setSquareFootage(e.target.value)}
                      required
                    />
                  </Grid>
                  <Grid item xs={12} sm={6}>
                    <TextField
                      fullWidth
                      type="number"
                      label="Number of Bedrooms"
                      variant="outlined"
                      value={bedrooms}
                      onChange={(e) => setBedrooms(e.target.value)}
                      required
                    />
                  </Grid>
                  <Grid item xs={12}>
                    <Button 
                      type="submit" 
                      variant="contained" 
                      color="primary" 
                      fullWidth
                      disabled={loading}
                    >
                      {loading ? <CircularProgress size={24} /> : 'Predict Price'}
                    </Button>
                  </Grid>
                </Grid>
              </form>
            </Paper>
            {error && (
              <Typography color="error" sx={{ mb: 2 }}>
                {error}
              </Typography>
            )}
            {predictedPrice && (
              <Paper elevation={3} sx={{ p: 3 }}>
                <Typography variant="h5" gutterBottom>
                  Predicted Price: ${predictedPrice.toLocaleString()}
                </Typography>
                {chartData && (
                  <Box sx={{ mt: 3 }}>
                    <Line 
                      data={chartData}
                      options={{
                        responsive: true,
                        plugins: {
                          legend: {
                            position: 'top',
                          },
                          title: {
                            display: true,
                            text: 'Price Predictions by Square Footage'
                          }
                        },
                        scales: {
                          x: {
                            type: 'linear',
                            position: 'bottom',
                            title: {
                              display: true,
                              text: 'Square Footage'
                            }
                          },
                          y: {
                            title: {
                              display: true,
                              text: 'Predicted Price ($)'
                            }
                          }
                        }
                      }}
                    />
                  </Box>
                )}
              </Paper>
            )}
          </Box>
        </Container>
      </ThemeProvider>
    </ErrorBoundary>
  );
}

class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true };
  }

  componentDidCatch(error, errorInfo) {
    console.log(error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return <h1>Something went wrong.</h1>;
    }
    return this.props.children;
  }
}

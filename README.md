# Content-Based Movie Recommendation System

This project demonstrates a content-based filtering approach for movie recommendations using the MovieLens dataset, with enhancements including genre weighting by rating, use of movie release year, RMSE evaluation, and a k-NN regression model.

## Files

- `exercise.py`: Main script for reading data, building user profiles, and generating recommendations.
- `movies.csv`: Contains movie metadata (movieId, title, genres).
- `ratings.csv`: Contains user ratings for movies (userId, movieId, rating, timestamp).
- `tags.csv`, `links.csv`: Not used in this example, but available for further feature engineering.

## How It Works

1. **Data Loading**: Reads `movies.csv` and `ratings.csv` using pandas.
2. **Feature Extraction**: Extracts genres from `movies.csv` as content features and extracts the movie release year from the title.
3. **User Profile Building**: For each user, genres are weighted by the actual ratings given (not just counts), and the average preferred release year is calculated.
4. **Recommendation**: For each user, recommends movies they haven't rated, scoring each by how well its genres and release year match their profile.
5. **Evaluation**: Calculates RMSE (Root Mean Squared Error) for the recommendation model and implements a k-NN regression model using one-hot encoded genres and release year as features.
6. **Visualization**: Plots a bar chart of genre preferences for a selected user, based on weighted sums of ratings per genre.

## Usage

1. Make sure you have Python 3 and the required packages:
   ```bash
   pip install pandas matplotlib scikit-learn
   ```
2. Place all CSV files and `exercise.py` in the same directory.
3. Run the script:
   ```bash
   python exercise.py
   ```
4. The script will print user profiles, top recommendations, RMSE values for both the simple and k-NN models, and show a genre preference plot.

## Customization

- To change the user for recommendations or plots, modify the `user_id` variable in `exercise.py`.
- You can extend the script to use tags, more features, or collaborative filtering for more advanced recommendations.

## Example Output

User 1 profile: genres={'Adventure': 373.0, 'Animation': 136.0, ...}, avg_year=None

Top recommendations for User 1:
movieId ... score
7441 81132 ... 2018.0
8597 117646 ... 1855.0
... (truncated)

RMSE for User 1: 2.3568
k-NN RMSE for User 1: 0.6441
Saved plot as user_1_genre_preferences.png

See OBSERVATIONS for more details on the methodology and results.
User 1 profile: {'Adventure': 74, 'Animation': 27, ...}
Top recommendations for User 1:
movieId title genres score
...
Top recommendation for each user:
User 1: ...
User 2: ...
...

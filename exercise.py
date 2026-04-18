import pandas as pd
# For plotting
import matplotlib.pyplot as plt


# 1. Read the CSV files
import re
movies = pd.read_csv('movies.csv')
ratings = pd.read_csv('ratings.csv')

# Extract release year from title
def extract_year(title):
	match = re.search(r'\((\d{4})\)', title)
	return int(match.group(1)) if match else None
movies['year'] = movies['title'].apply(extract_year)

# 2. Merge ratings with movies on movieId
data = pd.merge(ratings, movies, on='movieId')


# 3. Extract genres as features (split by '|')
def ensure_list(genres):
	if isinstance(genres, str):
		return genres.split('|')
	return genres
data['genres'] = data['genres'].apply(ensure_list)



# 4. Build user profiles weighted by actual rating
def build_user_profiles_weighted(df, min_rating=0.0):
	user_profiles = {}
	for user_id, group in df[df['rating'] >= min_rating].groupby('userId'):
		genre_weight = {}
		year_sum = 0
		year_count = 0
		for _, row in group.iterrows():
			for genre in row['genres']:
				genre_weight[genre] = genre_weight.get(genre, 0) + row['rating']
			# For year preference
			if 'year' in row and pd.notnull(row['year']):
				year_sum += row['year'] * row['rating']
				year_count += row['rating']
		# Store average preferred year (weighted by rating)
		avg_year = year_sum / year_count if year_count > 0 else None
		user_profiles[user_id] = {'genres': genre_weight, 'avg_year': avg_year}
	return user_profiles

# Merge year into data
data = pd.merge(data, movies[['movieId', 'year']], on='movieId', how='left')
user_profiles = build_user_profiles_weighted(data)


# Print a sample user profile
for user, profile in list(user_profiles.items())[:3]:
	print(f"User {user} profile: genres={profile['genres']}, avg_year={profile['avg_year']}")

# --- Recommend movies for a user (e.g., User 1) ---


def recommend_movies(user_id, user_profiles, data, movies, top_n=10):
	# Get movies already rated by the user
	rated_movie_ids = set(data[data['userId'] == user_id]['movieId'])
	# Candidate movies: not rated by user
	candidate_movies = movies[~movies['movieId'].isin(rated_movie_ids)].copy()
	# Ensure genres are lists
	candidate_movies['genres'] = candidate_movies['genres'].apply(ensure_list)
	user_profile = user_profiles[user_id]
	# Score each candidate movie by summing the user's weighted genre preferences and year preference
	def score_movie(row):
		genre_score = sum(user_profile['genres'].get(genre, 0) for genre in row['genres'])
		year_score = 0
		if user_profile['avg_year'] and pd.notnull(row['year']):
			# Penalize movies further from preferred year
			year_score = -abs(row['year'] - user_profile['avg_year']) / 5  # scale factor
		return genre_score + year_score
	candidate_movies['score'] = candidate_movies.apply(score_movie, axis=1)
	# Recommend top N movies
	recommendations = candidate_movies.sort_values('score', ascending=False).head(top_n)
	return recommendations[['movieId', 'title', 'genres', 'year', 'score']]

# Recommend movies for User 1
user_id = 1
recommendations = recommend_movies(user_id, user_profiles, data, movies, top_n=10)

print(f"\nTop recommendations for User {user_id}:")
print(recommendations)

# --- Calculate RMSE for User's Predictions ---
from sklearn.metrics import mean_squared_error
import numpy as np

# Predict ratings for movies the user has already rated


# Predict rating: sum of user's weighted genre preferences and year
def predict_rating(user_id, movie_genres, movie_year, user_profiles):
	user_profile = user_profiles[user_id]
	# Ensure genres is a list
	genres = ensure_list(movie_genres)
	genre_score = sum(user_profile['genres'].get(genre, 0) for genre in genres)
	year_score = 0
	if user_profile['avg_year'] and pd.notnull(movie_year):
		year_score = -abs(movie_year - user_profile['avg_year']) / 5
	return genre_score + year_score


# Prepare user ratings for ML model


# Prepare user ratings for ML model
user_ratings = data[data['userId'] == user_id].copy()
user_ratings['genres'] = user_ratings['genres'].apply(ensure_list)
# Ensure 'year' column exists and is not a duplicate like 'year_x' or 'year_y'
if 'year' not in user_ratings.columns:
	# Try to find a column with year info
	year_cols = [col for col in user_ratings.columns if 'year' in col]
	if year_cols:
		user_ratings['year'] = user_ratings[year_cols[0]]
	else:
		user_ratings['year'] = None
user_ratings['predicted'] = user_ratings.apply(
	lambda row: predict_rating(user_id, row['genres'], row['year'], user_profiles), axis=1)

# Normalize predictions to the rating scale (e.g., 0-5)
if user_ratings['predicted'].max() > 0:
	user_ratings['predicted'] = user_ratings['predicted'] / user_ratings['predicted'].max() * 5

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(user_ratings['rating'], user_ratings['predicted']))
print(f"RMSE for User {user_id}: {rmse:.4f}")

# --- Machine Learning Model: k-NN Regression Example ---
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MultiLabelBinarizer

# Prepare features: genres (one-hot), year (scaled)
mlb = MultiLabelBinarizer()
genre_features = mlb.fit_transform(user_ratings['genres'])
year_feature = user_ratings['year'].fillna(user_ratings['year'].mean()).values.reshape(-1, 1)
X = np.hstack([genre_features, year_feature])
y = user_ratings['rating'].values

# k-NN regression
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X, y)
user_ratings['knn_pred'] = knn.predict(X)
knn_rmse = np.sqrt(mean_squared_error(user_ratings['rating'], user_ratings['knn_pred']))
print(f"k-NN RMSE for User {user_id}: {knn_rmse:.4f}")

# --- Plot User 1's genre preferences ---
import matplotlib.pyplot as plt
profile = user_profiles[user_id]
genres = list(profile['genres'].keys())
counts = list(profile['genres'].values())
plt.figure(figsize=(10,5))
plt.bar(genres, counts, color='skyblue')
plt.title(f'User {user_id} Genre Preferences')
plt.xlabel('Genre')
plt.ylabel('Weighted Rating Sum')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f'user_{user_id}_genre_preferences.png')
plt.show()
print(f"Saved plot as user_{user_id}_genre_preferences.png")

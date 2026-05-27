import os
import sqlite3
import json
from flask import Flask, render_template, request, session, jsonify
from helpers import build_tfidf_vectors, cosine_similarity, DEFAULT_CATALOG

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

DATABASE_PATH = 'studyvibe.db'


def get_db():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute('''CREATE TABLE IF NOT EXISTS items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        artist TEXT,
        tags TEXT,
        mood TEXT,
        genre TEXT,
        energy INTEGER DEFAULT 5,
        acousticness REAL DEFAULT 0.5
    )''')
    conn.execute('''CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        item_id INTEGER,
        liked INTEGER,
        weight REAL DEFAULT 1.0
    )''')
    conn.commit()
    # Seed catalog if empty
    cur = conn.execute('SELECT COUNT(*) FROM items')
    if cur.fetchone()[0] == 0:
        for item in DEFAULT_CATALOG:
            conn.execute(
                'INSERT INTO items (title, artist, tags, mood, genre, energy, acousticness) VALUES (?,?,?,?,?,?,?)',
                (item['title'], item['artist'], ','.join(item['tags']), item.get('mood', ''), item.get('genre', ''),
                 item.get('energy', 5), item.get('acousticness', 0.5))
            )
        conn.commit()
    conn.close()


@app.route('/', methods=['GET', 'POST'])
def index():
    if 'session_id' not in session:
        session['session_id'] = os.urandom(16).hex()

    conn = get_db()
    items = conn.execute('SELECT * FROM items').fetchall()
    conn.close()

    catalog = []
    for row in items:
        catalog.append({
            'id': row['id'],
            'title': row['title'],
            'artist': row['artist'],
            'tags': row['tags'].split(','),
            'mood': row['mood'],
            'genre': row['genre'],
            'energy': row['energy'],
            'acousticness': row['acousticness']
        })

    recommendations = []
    user_input = {}

    if request.method == 'POST':
        mood = request.form.get('mood', '').strip()
        genre = request.form.get('genre', '').strip()
        energy = request.form.get('energy', '5').strip()
        focus_style = request.form.get('focus_style', '').strip()

        user_input = {
            'mood': mood,
            'genre': genre,
            'energy': int(energy) if energy.isdigit() else 5,
            'focus_style': focus_style
        }

        # Build query vector from user input
        query_text = f"{mood} {genre} {focus_style}".lower()

        # Retrieve feedback weights from DB for this session
        conn = get_db()
        feedback_rows = conn.execute(
            'SELECT item_id, liked, weight FROM feedback WHERE session_id = ?',
            (session['session_id'],)
        ).fetchall()
        conn.close()

        feedback_map = {}
        for fb in feedback_rows:
            feedback_map[fb['item_id']] = {'liked': fb['liked'], 'weight': fb['weight']}

        # Compute TF-IDF vectors
        doc_texts = []
        for item in catalog:
            text = ' '.join(item['tags']) + ' ' + item['mood'] + ' ' + item['genre']
            doc_texts.append(text.lower())
        doc_texts.append(query_text)

        vectors, feature_names = build_tfidf_vectors(doc_texts)
        query_vec = vectors[-1]
        doc_vecs = vectors[:-1]

        scored = []
        for i, item in enumerate(catalog):
            sim = cosine_similarity(query_vec, doc_vecs[i])
            # Apply feedback weight (learned relevance)
            weight = 1.0
            if item['id'] in feedback_map:
                fb = feedback_map[item['id']]
                if fb['liked']:
                    weight = 1.0 + 0.3 * fb['weight']
                else:
                    weight = 0.5 - 0.2 * fb['weight']
            # Energy match bonus
            energy_diff = abs(item['energy'] - user_input['energy'])
            energy_penalty = 0.1 * energy_diff
            score = sim * weight - energy_penalty

            scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        recommendations = []
        for score, item in scored[:10]:
            explanation = generate_explanation(item, user_input, score)
            recommendations.append({
                'id': item['id'],
                'title': item['title'],
                'artist': item['artist'],
                'tags': item['tags'],
                'score': round(score, 3),
                'explanation': explanation
            })

    return render_template(
        'index.html',
        recommendations=recommendations,
        user_input=user_input,
        moods=['chill', 'upbeat', 'focused', 'calm', 'energetic', 'melancholic', 'happy'],
        genres=['classical', 'jazz', 'lo-fi', 'ambient', 'electronic', 'acoustic', 'pop', 'rock', 'hip-hop', 'r&b'],
        focus_styles=['deep work', 'reading', 'writing', 'coding', 'creative', 'studying', 'memorization']
    )


@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.get_json()
    item_id = data.get('item_id')
    liked = data.get('liked')  # True / False
    session_id = session.get('session_id')
    if not all([item_id, liked is not None, session_id]):
        return jsonify({'status': 'error', 'message': 'Missing fields'}), 400

    conn = get_db()
    existing = conn.execute(
        'SELECT id, weight FROM feedback WHERE session_id = ? AND item_id = ?',
        (session_id, item_id)
    ).fetchone()
    if existing:
        # update weight: increase on like, decrease on dislike
        new_weight = existing['weight'] + (0.2 if liked else -0.2)
        new_weight = max(0.1, min(3.0, new_weight))
        conn.execute(
            'UPDATE feedback SET liked = ?, weight = ? WHERE id = ?',
            (1 if liked else 0, new_weight, existing['id'])
        )
    else:
        conn.execute(
            'INSERT INTO feedback (session_id, item_id, liked, weight) VALUES (?,?,?,?)',
            (session_id, item_id, 1 if liked else 0, 1.0)
        )
    conn.commit()
    conn.close()
    return jsonify({'status': 'ok'})


def generate_explanation(item, user_input, score):
    """Generate a short explanation for the recommendation."""
    reasons = []
    if user_input.get('mood') and item['mood'].lower() == user_input['mood'].lower():
        reasons.append(f"matches your {user_input['mood']} mood")
    if user_input.get('genre') and item['genre'].lower() == user_input['genre'].lower():
        reasons.append(f"same genre ({item['genre']})")
    if user_input.get('focus_style'):
        reasons.append(f"great for {user_input['focus_style']}")
    if user_input.get('energy'):
        diff = abs(item['energy'] - user_input['energy'])
        if diff <= 1:
            reasons.append("energy level fits your session")
    if not reasons:
        reasons.append("similar vibes to what helps you focus")
    return f"You might like **{item['title']}** by {item['artist']} because it {', '.join(reasons)}."


if __name__ == '__main__':
    init_db()
    app.run(debug=True)
# nudge
# good enough
# not sure why
# good enough
# nudge

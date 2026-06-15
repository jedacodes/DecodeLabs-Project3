"""
DecodeLabs AI Engineering Track
Project 3: AI Recommendation Logic (Tech Stack Matchmaker)
Author: Paul Femi-Adejobi
Batch: 2026
Description: A content-based filtering recommendation engine utilizing 
             TF-IDF vector mapping and Cosine Similarity alignments.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def run_recommendation_pipeline():
    print("============================================================")
    print("        DECODELABS DIGITAL MATCHMAKER ENGINE v3.0.0        ")
    print("   [Recommendation Logic Pipeline | Content-Based Filter]   ")
    print("============================================================\n")

    # ----------------------------------------------------------------
    # PHASE 1 & 2: INGESTION LAYER (Mocking dataset for raw_skills.csv mapping)
    # ----------------------------------------------------------------
    # Blueprint: Core career path item profiles mapped directly to intrinsic attributes
    job_roles_dataset = [
        {"role": "Data Scientist", "skills": "Python, SQL, Machine Learning, Data Analysis, Statistics"},
        {"role": "DevOps Engineer", "skills": "AWS, Cloud Computing, Docker, Kubernetes, CI/CD, Automation"},
        {"role": "Backend Developer", "skills": "Java, Python, SQL, APIs, Databases, Spring Boot, Git"},
        {"role": "Frontend Developer", "skills": "JavaScript, React, HTML, CSS, Web Design, UI/UX, TypeScript"},
        {"role": "Cloud Architect", "skills": "AWS, Azure, Cloud Computing, System Architecture, Security, Network"}
    ]
    
    print("[STEPS 1 & 2] Running Ingestion: Capturing User Profile...")
    print(" -> Requirements Check: Minimum 3 preferences required for density validation.")
    
    # Simulating UI Input Array choices or onboarding preferences
    user_input_skills = ["Python", "Cloud Computing", "Automation"]
    print(f" -> User Input Vector Ingested: {user_input_skills}\n")
    
    # Combine user state directly into the vector mapping space to align conventions
    user_profile_string = " ".join(user_input_skills)
    corpus = [role["skills"] for role in job_roles_dataset] + [user_profile_string]

    # ----------------------------------------------------------------
    # PHASE 3: SCORING & VECTOR MAPPING LAYER
    # ----------------------------------------------------------------
    print("[STEP 3] Entering Similarity Engine: Building Vector Mapping...")
    # Statistical revolution to damp out generic terms and reward unique attributes
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    # Isolate item matrices and the fresh user profile array vector
    items_vectors = tfidf_matrix[:-1]
    user_vector = tfidf_matrix[-1]
    
    # Calculate Magnitude-Invariant Angular Alignment across shared vocabulary space
    print(" -> Calculating Cosine Similarity orientations...")
    similarity_scores = cosine_similarity(user_vector, items_vectors).flatten()

    # ----------------------------------------------------------------
    # PHASE 4: SORTING & FILTERING (Generating Top-N recommendations)
    # ----------------------------------------------------------------
    print("\n[STEP 4] Executing Assembly Line Sorting and Truncation...")
    
    # Append calculated percentages back onto the primary data records
    for idx, score in enumerate(similarity_scores):
        job_roles_dataset[idx]["match_score"] = score
        
    # Organize dataset structures cleanly in descending matching rank
    ranked_recommendations = sorted(job_roles_dataset, key=lambda x: x["match_score"], reverse=True)
    
    # Structural Filter: Cut off exactly at Top 3 to prevent Choice Overload
    top_n_cutoff = 3
    final_recommendations = ranked_recommendations[:top_n_cutoff]
    
    print("\n============================================================")
    print("        TARGET OUTPUT GENERATED: TOP-3 MATCHMAKER LIST       ")
    print("============================================================")
    for rank, item in enumerate(final_recommendations, start=1):
        print(f" Rank {rank} | {item['role']}")
        print(f"        -> Angular Preference Match: {item['match_score']*100:.2f}%")
        print(f"        -> Core Attributes mapped: {item['skills']}")
    print("============================================================")


if __name__ == "__main__":
    run_recommendation_pipeline()
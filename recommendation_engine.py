"""
DecodeLabs AI Engineering Track
Project 3: AI Recommendation Logic (Tech Stack Matchmaker)
Author: Paul Femi-Adejobi
Batch: 2026
Description: An interactive content-based filtering recommendation engine 
             utilizing dynamic user input, TF-IDF, and Cosine Similarity.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def run_recommendation_pipeline():
    print("============================================================")
    print("        DECODELABS DIGITAL MATCHMAKER ENGINE v3.5.0        ")
    print("   [Recommendation Logic Pipeline | Content-Based Filter]   ")
    print("============================================================\n")

    # Core career path item profiles mapped directly to intrinsic attributes
    job_roles_dataset = [
        {"role": "Data Scientist", "skills": "Python, SQL, Machine Learning, Data Analysis, Statistics"},
        {"role": "DevOps Engineer", "skills": "AWS, Cloud Computing, Docker, Kubernetes, CI/CD, Automation"},
        {"role": "Backend Developer", "skills": "Java, Python, SQL, APIs, Databases, Spring Boot, Git"},
        {"role": "Frontend Developer", "skills": "JavaScript, React, HTML, CSS, Web Design, UI/UX, TypeScript"},
        {"role": "Cloud Architect", "skills": "AWS, Azure, Cloud Computing, System Architecture, Security, Network"}
    ]
    
    print("[STEP 1: INGESTION] Capturing User State...")
    print(" -> Requirement: Enter 3 technical skills or interests to validate your profile density.\n")
    
    # Dynamically gathering live inputs from the user via the terminal
    user_input_skills = []
    for i in range(1, 4):
        skill = input(f" Enter preference/interest #{i}: ").strip()
        while not skill:
            skill = input(f" Input cannot be empty. Please enter preference/interest #{i}: ").strip()
        user_input_skills.append(skill)
        
    print(f"\n -> Successfully Ingested User Choices: {user_input_skills}\n")
    
    # Combine user state directly into the vector mapping space to align conventions
    user_profile_string = " ".join(user_input_skills)
    corpus = [role["skills"] for role in job_roles_dataset] + [user_profile_string]

    # [STEP 2 & 3: PROCESS]
    print("[STEPS 2 & 3: PROCESS] Entering Similarity Engine...")
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    items_vectors = tfidf_matrix[:-1]
    user_vector = tfidf_matrix[-1]
    
    # Calculate Magnitude-Invariant Angular Alignment
    similarity_scores = cosine_similarity(user_vector, items_vectors).flatten()

    # [STEP 4: SORTING & FILTERING]
    print(" -> Organizing and truncating matching metrics...")
    for idx, score in enumerate(similarity_scores):
        job_roles_dataset[idx]["match_score"] = score
        
    ranked_recommendations = sorted(job_roles_dataset, key=lambda x: x["match_score"], reverse=True)
    
    # Truncate output to generate the Top-3 items list to prevent choice overload
    final_recommendations = ranked_recommendations[:3]
    
    print("\n============================================================")
    print("        TARGET OUTPUT GENERATED: TOP-3 MATCHMAKER LIST       ")
    print("============================================================")
    for rank, item in enumerate(final_recommendations, start=1):
        # Handle zero-match scenarios gracefully (User Cold Start defense)
        if item['match_score'] == 0:
            print(f" Rank {rank} | No high-confidence match found for your input combination.")
        else:
            print(f" Rank {rank} | {item['role']}")
            print(f"        -> Angular Preference Match: {item['match_score']*100:.2f}%")
            print(f"        -> Core Attributes mapped: {item['skills']}")
    print("============================================================")

if __name__ == "__main__":
    run_recommendation_pipeline()
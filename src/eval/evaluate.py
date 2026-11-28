import csv
import time
from src.config import PATHS
from src.agent.agent import SupportAgent # Import your NEW agent

def check_facts(answer: str, must_include: str) -> bool:
    """Checks if the answer contains all the required facts."""
    if not must_include:
        return True
    answer_lower = answer.lower()
    facts = [f.strip().lower() for f in must_include.split(";") if f.strip()]
    for fact in facts:
        alternatives = [a.strip() for a in fact.split("/")]
        if not any(alt in answer_lower for alt in alternatives):
            return False
    return True

def run_evaluation():
    print("Loading practice questions...")
    questions_path = PATHS.practice / "questions.csv"
    
    with open(questions_path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    answerable_qs = [q for q in reader if q.get("answerable", "").lower() == "true"]
    print(f"Loaded {len(answerable_qs)} answerable questions for evaluation.\n")

    # Initialize the FULL agent (RAG + Tools + LLM)
    agent = SupportAgent()
    
    correct = 0

    for i, q in enumerate(answerable_qs):
        question = q["question"]
        must_include = q["must_include"]
        
        print(f"[{i+1}/{len(answerable_qs)}] {question[:50]}...", end="", flush=True)

        try:
            # Run it through the actual Agent!
            answer = agent.chat(question)
            
            # Reset agent history for the next question so context doesn't bleed over
            agent.history = [] 
            
            if check_facts(answer, must_include):
                correct += 1
                print(" [✓]")
            else:
                print(" [✗]")
                # Optional: Print the failure to see why it missed
                # print(f"   Missed: {must_include}")
                # print(f"   Got: {answer[:100]}...")
                
        except Exception as e:
            print(f" [ERROR: {e}]")
            
        # Small sleep to avoid Groq rate limits (especially since tools use extra tokens)
        time.sleep(1)

    print("\n" + "="*40)
    print("FINAL AGENT EVALUATION RESULTS")
    print("="*40)
    print(f"Total Questions: {len(answerable_qs)}")
    print(f"Agent Accuracy (RAG + Tool Calling): {correct}/{len(answerable_qs)} ({(correct/len(answerable_qs))*100:.1f}%)")
    print("="*40)

if __name__ == "__main__":
    run_evaluation()
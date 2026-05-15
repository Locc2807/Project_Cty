"""
Quick start script to verify setup and guide through first-time configuration.
Run this script first to ensure everything is properly configured.
"""

import os
import sys
from pathlib import Path


def print_header(text: str):
    """Print formatted header."""
    print("\n" + "=" * 80)
    print(text.center(80))
    print("=" * 80 + "\n")


def print_step(number: int, text: str):
    """Print formatted step."""
    print(f"\n{'─' * 80}")
    print(f"STEP {number}: {text}")
    print('─' * 80)


def check_python_version():
    """Check if Python version is compatible."""
    print_step(1, "Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        return False
    
    print("✅ Python version is compatible")
    return True


def check_virtual_environment():
    """Check if running in virtual environment."""
    print_step(2, "Checking Virtual Environment")
    
    in_venv = hasattr(sys, 'real_prefix') or (
        hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )
    
    if in_venv:
        print("✅ Running in virtual environment")
        return True
    else:
        print("⚠️  Not running in virtual environment")
        print("\nRecommended: Create and activate a virtual environment:")
        print("  python -m venv venv")
        print("  venv\\Scripts\\activate  # Windows")
        print("  source venv/bin/activate  # macOS/Linux")
        
        response = input("\nContinue anyway? (y/n): ").strip().lower()
        return response == 'y'


def check_dependencies():
    """Check if required packages are installed."""
    print_step(3, "Checking Dependencies")
    
    required_packages = [
        'langchain',
        'chromadb',
        'openai',
        'pydantic',
        'dotenv'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - NOT INSTALLED")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("\nInstall dependencies with:")
        print("  pip install -r requirements.txt")
        return False
    
    print("\n✅ All required packages are installed")
    return True


def check_env_file():
    """Check if .env file exists and has required variables."""
    print_step(4, "Checking Environment Configuration")
    
    env_path = Path(".env")
    
    if not env_path.exists():
        print("❌ .env file not found")
        print("\nCreate .env file:")
        print("  1. Copy .env.example to .env")
        print("  2. Add your OpenAI API key")
        print("\nOn Windows:")
        print("  copy .env.example .env")
        print("\nOn macOS/Linux:")
        print("  cp .env.example .env")
        return False
    
    print("✅ .env file exists")
    
    # Check for API key
    with open(env_path, 'r') as f:
        content = f.read()
    
    if 'OPENAI_API_KEY=' in content:
        # Check if it's not the placeholder
        if 'your_openai_api_key_here' in content or 'sk-' not in content:
            print("⚠️  OpenAI API key appears to be a placeholder")
            print("\nPlease edit .env and add your actual OpenAI API key:")
            print("  OPENAI_API_KEY=sk-your-actual-key-here")
            return False
        else:
            print("✅ OpenAI API key is configured")
            return True
    else:
        print("❌ OPENAI_API_KEY not found in .env")
        return False


def check_data_directory():
    """Check if data directory exists and has files."""
    print_step(5, "Checking Data Directory")
    
    data_path = Path("data")
    
    if not data_path.exists():
        print("❌ data/ directory not found")
        print("\nCreating data/ directory...")
        data_path.mkdir(exist_ok=True)
        print("✅ data/ directory created")
    else:
        print("✅ data/ directory exists")
    
    # Check for files
    files = list(data_path.glob("*.*"))
    supported_extensions = ['.pdf', '.docx', '.doc', '.txt', '.json']
    doc_files = [f for f in files if f.suffix.lower() in supported_extensions]
    
    if doc_files:
        print(f"✅ Found {len(doc_files)} document(s):")
        for f in doc_files[:5]:  # Show first 5
            print(f"  • {f.name}")
        if len(doc_files) > 5:
            print(f"  ... and {len(doc_files) - 5} more")
        return True
    else:
        print("⚠️  No documents found in data/ directory")
        print("\nA sample document has been provided: data/sample_document.txt")
        print("Add your own documents (PDF, DOCX, TXT, JSON) to the data/ folder")
        return True


def check_database():
    """Check if ChromaDB has been initialized."""
    print_step(6, "Checking Vector Database")
    
    db_path = Path("chroma_db")
    
    if not db_path.exists():
        print("⚠️  Vector database not initialized")
        print("\nRun the ingestion pipeline to process documents:")
        print("  python ingest_pipeline.py")
        return False
    
    print("✅ Vector database directory exists")
    
    # Try to check document count
    try:
        from core.vector_db import VectorDBManager
        db = VectorDBManager()
        count = db.get_collection_count()
        
        if count > 0:
            print(f"✅ Database contains {count} document(s)")
            return True
        else:
            print("⚠️  Database is empty")
            print("\nRun the ingestion pipeline:")
            print("  python ingest_pipeline.py")
            return False
    except Exception as e:
        print(f"⚠️  Could not check database: {e}")
        return False


def print_next_steps(all_checks_passed: bool):
    """Print next steps based on check results."""
    print_header("NEXT STEPS")
    
    if all_checks_passed:
        print("🎉 Your RAG system is ready to use!\n")
        print("Try these commands:\n")
        print("1. Test the system:")
        print("   python test_system.py\n")
        print("2. Query the system (interactive mode):")
        print("   python app.py\n")
        print("3. Query with a specific question:")
        print('   python app.py "What is machine learning?"\n')
        print("4. Add more documents:")
        print("   - Place files in data/ folder")
        print("   - Run: python ingest_pipeline.py\n")
    else:
        print("⚠️  Setup incomplete. Please complete the following:\n")
        print("1. Install dependencies:")
        print("   pip install -r requirements.txt\n")
        print("2. Configure environment:")
        print("   - Copy .env.example to .env")
        print("   - Add your OpenAI API key\n")
        print("3. Run ingestion pipeline:")
        print("   python ingest_pipeline.py\n")
        print("4. Run this script again to verify:")
        print("   python quick_start.py\n")
    
    print("📚 For detailed instructions, see:")
    print("   - README.md")
    print("   - SETUP_GUIDE.md")


def main():
    """Main entry point."""
    print_header("RAG SYSTEM - QUICK START SETUP")
    print("This script will verify your setup and guide you through configuration.\n")
    
    checks = [
        ("Python Version", check_python_version),
        ("Virtual Environment", check_virtual_environment),
        ("Dependencies", check_dependencies),
        ("Environment File", check_env_file),
        ("Data Directory", check_data_directory),
        ("Vector Database", check_database),
    ]
    
    results = []
    
    for name, check_func in checks:
        try:
            result = check_func()
            results.append(result)
        except Exception as e:
            print(f"\n❌ Error during {name} check: {e}")
            results.append(False)
    
    # Summary
    print_header("SETUP SUMMARY")
    
    passed = sum(results)
    total = len(results)
    
    print(f"Checks Passed: {passed}/{total}\n")
    
    for i, (name, _) in enumerate(checks):
        status = "✅" if results[i] else "❌"
        print(f"{status} {name}")
    
    all_checks_passed = all(results)
    
    print_next_steps(all_checks_passed)
    
    print("\n" + "=" * 80 + "\n")
    
    return 0 if all_checks_passed else 1


if __name__ == "__main__":
    sys.exit(main())

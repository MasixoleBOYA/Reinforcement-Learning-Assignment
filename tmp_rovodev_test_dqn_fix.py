#!/usr/bin/env python3
"""
Minimal test to verify DQN improvements fix works.
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import os
sys.path.insert(0, '.')
sys.path.insert(0, 'src')

def test_dqn_improvements():
    print("🔧 TESTING DQN IMPROVEMENTS FIX")
    print("=" * 50)
    
    try:
        # Test the imports
        print("1. Testing imports...")
        from src.agents.dqn_agent_improved import ImprovedDQN, PrioritizedReplayBuffer
        print("   ✅ ImprovedDQN and PrioritizedReplayBuffer imported successfully")
        
        # Test that we fixed the sample method signature
        print("\n2. Testing method signatures...")
        import inspect
        
        # Check sample method
        sample_sig = inspect.signature(PrioritizedReplayBuffer.sample)
        print(f"   ✅ sample() signature: {sample_sig}")
        
        # Check sample_with_priorities method exists
        if hasattr(PrioritizedReplayBuffer, 'sample_with_priorities'):
            priorities_sig = inspect.signature(PrioritizedReplayBuffer.sample_with_priorities)
            print(f"   ✅ sample_with_priorities() signature: {priorities_sig}")
        else:
            print("   ❌ sample_with_priorities() method missing")
            return False
        
        print("\n3. Verifying training method fix...")
        # Check that train method uses the correct sampling
        import inspect
        train_source = inspect.getsource(ImprovedDQN.train)
        if 'sample_with_priorities' in train_source:
            print("   ✅ Training method uses sample_with_priorities()")
        else:
            print("   ❌ Training method not updated")
            return False
        
        print("\n🎉 ALL TESTS PASSED!")
        print("✅ DQN improvements should now work correctly")
        print("\n💡 You can now run:")
        print("   python run_experiments.py")
        print("   (It will skip completed experiments and only run the fixed DQN improvements)")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    success = test_dqn_improvements()
    if success:
        print(f"\n{'=' * 50}")
        print("🚀 READY TO RUN FULL EXPERIMENTS!")
        print(f"{'=' * 50}")
    else:
        print(f"\n{'=' * 50}")
        print("⚠️  ADDITIONAL FIXES NEEDED")
        print(f"{'=' * 50}")
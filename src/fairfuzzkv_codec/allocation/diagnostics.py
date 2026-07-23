from typing import List
from fairfuzzkv_codec.allocation.solvers import CohortOption

class Diagnostics:
    @staticmethod
    def print_marginal_decay(bits: List[float], distortions: List[float]):
        """
        Prints the marginal decay of distortion per bit.
        """
        print("Bit | Distortion | Marginal Decay (dD/db)")
        print("----|------------|-----------------------")
        for i in range(len(bits)):
            b = bits[i]
            d = distortions[i]
            if i == 0:
                print(f"{b:3.1f} | {d:10.4f} | -")
            else:
                db = bits[i] - bits[i-1]
                dd = distortions[i-1] - distortions[i]
                decay = dd / db if db > 0 else 0
                print(f"{b:3.1f} | {d:10.4f} | {decay:10.4f}")
                
    @staticmethod
    def print_allocation_summary(choices: List[CohortOption], total_budget: int, actual_cost: int):
        """
        Visualizes the budget allocation per cohort using text bars.
        """
        print("\nBudget Allocation Summary")
        print(f"Total Budget: {total_budget}")
        print(f"Actual Cost:  {actual_cost}")
        print(f"Utilization:  {actual_cost/total_budget*100:.1f}%\n")
        
        max_cost = max([opt.cost for opt in choices] + [1])
        
        print("Cohort | Bits | Cost       | Allocation Bar")
        print("-------|------|------------|---------------------------------")
        for i, opt in enumerate(choices):
            bar_len = int(30 * (opt.cost / max_cost))
            bar = "█" * bar_len
            print(f"{i:6d} | {opt.bit_level:4.1f} | {opt.cost:10d} | {bar}")

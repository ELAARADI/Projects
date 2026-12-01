#include <vector>
#include <unordered_map>
#include <algorithm>
#include <iostream>

std::vector<int> twoSum(std::vector<int>& nums, int target) {
    std::unordered_map<int, int> map;
    
    for (int i = 0; i < nums.size(); i++) {
        int complement = target - nums[i];
        
        if (map.find(complement) != map.end()) {
            return {map[complement], i};
        }
        
        map[nums[i]] = i;
    }
    
    return {};
}

//Given an integer x, return true if x is a palindrome, and false otherwise.
bool isPalindrome(int x) {
    if (x < 0) {
        return false;
    }
    
    int original = x;
    int reversed = 0;
    
    while (x > 0) {
        int digit = x % 10;
        reversed = reversed * 10 + digit;
        x /= 10;
    }
    
    return original == reversed;
}

int main() 
{
    std::vector<int> nums = {2, 7, 11, 15};
    auto it = nums.begin();
    auto idx_left   = distance(nums.begin(), it);
    int target = 9;
    transform(nums.begin(), nums.end(), nums.begin(), [](int target){ return 5+target;});
    for (size_t i = 0; i < nums.size(); i++)
    {
        std::cout<<nums[i]<<std::endl;
    }


    std::vector<int> result = twoSum(nums, target);
    
    return 0;
}
"""Settings required to compare the interaction inside ordinary multiplications."""
LAYERS={'q25':[20],'q35s':[17,19],'q35m':[23],'q35b':[23]}
ARMS=[
    'same','sum','mixed','no_c','input','no_local','no_gate','no_norm',
    'matched','noise','sign','reverse','sum_noise','sum_sign','sum_matched','mixed_matched',
    'no_digit','no_other','sum_digit','sum_other','first_only','later_only','rand_sub','sum_rand_sub',
]

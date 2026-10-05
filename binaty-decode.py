def binary_string_to_file(input_filename, output_filename):
    # 1. Read hex string from file
    with open(input_filename, "r") as f:
        hex_str = f.read()
    
    # 2. Clean the string by removing spaces and newlines
    cleaned_hex = hex_str.replace(" ", "").replace("\n", "").strip()
    
    # 3. Convert the clean Hex string into actual bytes
    byte_data = bytes.fromhex(cleaned_hex)
    
    # 4. Save the actual bytes as a file
    with open(output_filename, "wb") as f:
        f.write(byte_data)
    print(f"Success! File saved to {output_filename}")


# Example usage
binary_string_to_file("hex.txt", "anthropics-docs.7z")



# def binary_string_to_file(hex_str, output_filename):
    # # 1. Clean the string by removing spaces and newlines
    # cleaned_hex = hex_str.replace(" ", "").replace("\n", "").strip()
    
    # # 2. Convert the clean Hex string into actual bytes
    # byte_data = bytes.fromhex(cleaned_hex)
    
    # # 3. Save the actual bytes as a file
    # with open(output_filename, "wb") as f:
        # f.write(byte_data)
    # print(f"Success! File saved to {output_filename}")

# # Example usage (This represents "AB" in binary strings)
# raw_string = "" 
# binary_string_to_file(raw_string, "form16-2025-2026.zip")

import argparse
import subprocess
import sys
import yaml
from pathlib import Path


def load_yaml_config(config_path):
    """Load and parse YAML configuration file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"Error: Config file '{config_path}' not found.")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {e}")
        sys.exit(1)


def build_command(config):
    """Build the training command from config dictionary."""
    entrypoint = config.get("entrypoint", "main_train.py")
    cmd = f"python {entrypoint}"
    
    # Iterate through config items and build command-line arguments
    for key, value in config.items():
        if key == "entrypoint":
            continue
        if key == 'bf16' and value is True:
            cmd += f" --{key} true"
        elif key == 'report_to' and value is None:
            cmd += f" --{key} none"
        elif value is True:
            # Boolean flags (e.g., --verbose)
            cmd += f" --{key}"
        elif value is False or value is None:
            # Skip False or None values
            continue
        else:
            # Regular key-value arguments
            cmd += f" --{key} {value}"
    
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Run training script with arguments from YAML config file"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML configuration file"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    print(f"Loading configuration from: {args.config}")
    config = load_yaml_config(args.config)
    
    # Build command
    command = build_command(config)
    print(f"Executing command: {command}")
    
    # Execute command with shell=True to inherit environment variables
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            text=True
        )
        sys.exit(result.returncode)
    except subprocess.CalledProcessError as e:
        print(f"Error: Command failed with exit code {e.returncode}")
        sys.exit(e.returncode)
    except Exception as e:
        print(f"Error executing command: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
启动Web可视化看板
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from web_app.dashboard import run_dashboard


def main():
    """主函数"""
    print("=" * 60)
    print("客户分类系统 - Web可视化看板启动器")
    print("=" * 60)
    
    import argparse
    
    parser = argparse.ArgumentParser(description='客户分类系统Web看板')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='主机地址 (默认: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=5000, help='端口号 (默认: 5000)')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    
    args = parser.parse_args()
    
    print(f"\n配置信息:")
    print(f"  主机地址: {args.host}")
    print(f"  端口号: {args.port}")
    print(f"  调试模式: {'启用' if args.debug else '禁用'}")
    
    try:
        run_dashboard(host=args.host, port=args.port, debug=args.debug)
    except KeyboardInterrupt:
        print("\n\n用户中断，停止服务器")
        sys.exit(0)
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
